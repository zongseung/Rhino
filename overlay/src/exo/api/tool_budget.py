"""Adapt normalized chat messages to the Rust result limiter, before fan-out."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from time import perf_counter

from loguru import logger
from exo.api import exo_tool_budget
from exo.shared.types.text_generation import TextGenerationTaskParams


@lru_cache(maxsize=1)
def _tokenizer(model):
    from tokenizers import Tokenizer
    from exo.download.download_utils import build_model_path
    return Tokenizer.from_file(str(build_model_path(model) / "tokenizer.json"))


_ROOT = Path(__file__).resolve().with_name("context_mode")
_NODE = next((p for p in (
    "/opt/homebrew/bin/node", "/usr/local/bin/node",
    "/Applications/ChatGPT.app/Contents/Resources/node",
) if Path(p).is_file()), None)


def _rank(jobs):
    """Batch once per HTTP request. Restrict the child to reading the pinned code."""
    if not jobs or not _NODE:
        return {}
    try:
        raw = json.dumps(list(jobs.values()), ensure_ascii=False).encode()
        if len(raw) > 2_000_000:
            return {}
        out = subprocess.run(
            [_NODE, "--permission", "--allow-fs-read="+str(_ROOT), "exo/select.ts"],
            input=raw, cwd=_ROOT, env={"LANG": "C"}, timeout=2,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        )
        matches = json.loads(out.stdout)
        if not isinstance(matches, list) or len(matches)!=len(jobs):
            return {}
        return dict(zip(jobs, matches))
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.warning("Context Mode unavailable, using native Rust selection")
        return {}


def _stable_inputs(task: TextGenerationTaskParams) -> TextGenerationTaskParams:
    """Keep permission filtering intact. No cross-request text cache."""
    updates = {}
    tools = task.tools or []
    if len(tools) > 1 and all(t.get("type") == "function" and
                              isinstance(t.get("function"), dict) for t in tools):
        names = [t["function"].get("name") for t in tools]
        if (all(isinstance(n, str) and n for n in names)
                and len(set(names)) == len(names) and names != sorted(names)):
            updates["tools"] = sorted(tools, key=lambda t: t["function"]["name"])
    messages = task.chat_template_messages or []
    first = {}
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, str):
            continue
        if not content.startswith("<skill_content "):
            continue
        block, sep, rest = content.partition("</skill_content>")
        if not sep or "<skill_content " in block[1:] or len(block) < 512:
            continue
        # Only fold an identical, complete skill body already present in this
        # request. Preserve the new invocation, arguments and following text.
        if block in first:
            header, _, _body = block.partition(">")
            ref = f"{header}>Use the identical skill instructions in message {first[block]} above.{sep}"
            updates.setdefault("chat_template_messages", list(messages))[i] = {
                **msg, "content": ref + rest,
            }
        else:
            first[block] = i + 1
    return task.model_copy(update=updates) if updates else task


def limit_tools(task: TextGenerationTaskParams) -> TextGenerationTaskParams:
    messages = task.chat_template_messages
    if not messages or "nemotron-labs-cascade-3-30b-a3b" not in str(task.model).lower():
        return task
    task = _stable_inputs(task)
    messages = task.chat_template_messages or []
    if not any(m.get("role") == "tool" for m in messages):
        return task
    started = perf_counter()
    calls = {}
    updated = list(messages)
    changes = []
    jobs = {}
    tools = {}
    query = ""
    for index, msg in enumerate(messages):
        if msg.get("role") == "user":
            # Bind each read to its own turn, keeping older prefixes stable.
            prompt = msg.get("content")
            query = prompt.split("<file ", 1)[0].strip()[:2048] if isinstance(prompt, str) else ""
        elif msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or ():
                if call.get("id"):
                    fn = call.get("function") or {}
                    intent = ""
                    if fn.get("name") == "read":
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except (ValueError, RecursionError):
                                args = None
                        if isinstance(args, dict) and not ({"offset", "limit"} & args.keys()):
                            intent = query
                    calls[call["id"]] = (fn.get("name"), intent)
        elif msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            tool, intent = calls.get(msg.get("tool_call_id"), (msg.get("name"), ""))
            if tool not in ("read", "glob", "grep", "shell", "bash"):
                continue
            tools[index] = tool, intent
            if (tool == "read" and intent and len(jobs)<32
                    and msg["content"].startswith("Read file ")
                    and len(msg["content"].encode())>4096):
                jobs[index] = {"query": intent, "text": msg["content"]}
    hits = _rank(jobs)
    for index, (tool, intent) in tools.items():
        msg = messages[index]
        content = msg["content"]
        selection = hits.get(index) or {}
        route = "codex" if tool in ("shell","bash") else "native"
        result = None
        tok = _tokenizer(task.model)
        if selection.get("route") == "fts5":
            result = exo_tool_budget.from_candidates(content, tok, False, selection["candidates"])
            if result:
                route = "fts5"
        elif selection.get("route") == "outline":
            route = "fts5-outline"
        if not result:
            result = exo_tool_budget.limit(tool, content, tok, intent)
        if result:
            text, original, used = result
            updated[index] = {**msg, "content": text}
            changes.append((tool, route, original, used))
    if not changes:
        return task
    logger.info("Rust tool budgets: {} ({:.1f} ms)", changes, (perf_counter()-started)*1000)
    # Chat adapter stores only user/assistant/developer turns in task.input.
    return task.model_copy(update={"chat_template_messages": updated})
