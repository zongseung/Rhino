use crate::{codex_truncate, common, search};
use serde_json::Value;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use tokenizers::Tokenizer;

/// limit() results by exact (tool, text, query), so a hash collision cannot swap content.
// ponytail: holds the latest request with tool results only, so interleaved
// sessions evict each other. Keep one per session if that becomes common.
pub type Cache = HashMap<(String, String, String), Option<String>>;

fn limit(
    tok: &Tokenizer,
    tool: &str,
    text: &str,
    query: &str,
) -> tokenizers::Result<Option<String>> {
    let Some(max) = common::budget(tool) else {
        return Ok(None);
    };
    let encoded = tok.encode(text, false)?;
    if encoded.len() <= max {
        return Ok(None);
    }
    let count = |v: &str| tok.encode(v, false).map(|t| t.len());
    if tool == "read" && !query.is_empty() {
        if let Some(page) = search::Page::parse(text) {
            if let Some(part) = page.select(query, count)? {
                return Ok(Some(part));
            }
        }
    }
    let shell = matches!(tool, "bash" | "shell");
    let mut keep = max - 20;
    loop {
        let mut end = encoded.get_offsets()[keep].0.min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let part = if shell {
            codex_truncate::truncate_middle_with_marker(
                text,
                end.max(48),
                "\n[Middle of command output omitted.]\n",
            )
        } else {
            common::preview(tool, text, end)
        };
        let n = count(&part)?;
        if n <= max {
            return Ok(Some(part));
        }
        if keep == 0 {
            return Err("Cannot fit tool result".into());
        }
        keep = keep.saturating_sub((n - max).max(8));
    }
}

fn tool_name(t: &Value) -> &str {
    t["function"]["name"].as_str().unwrap_or("")
}

fn sort_tools(input: &mut Value) {
    if let Some(tools) = input["tools"].as_array_mut() {
        let mut names = HashSet::new();
        if tools.iter().all(|t| {
            t["type"] == "function"
                && !tool_name(t).is_empty()
                && names.insert(tool_name(t).to_owned())
        }) {
            tools.sort_by(|a, b| tool_name(a).cmp(tool_name(b)));
        }
    }
}

fn cap_summary(input: &mut Value) {
    let Some(ms) = input["messages"].as_array() else {
        return;
    };
    let mut rev = ms.iter().rev();
    let Some(mut last) = rev.next() else { return };
    if last["role"] != "user" {
        return;
    }
    if last["content"]
        .as_str()
        .unwrap_or("")
        .starts_with("The previous response did not fill in the required summary template")
    {
        let Some(previous) = rev.next() else { return };
        last = previous;
    }
    let prompt = last["content"].as_str().unwrap_or("");
    if last["role"] == "user"
        && ["<template>", "## Objective", "## Next Move", "</template>"]
            .iter()
            .all(|s| prompt.contains(*s))
    {
        input["max_tokens"] = input["max_tokens"]
            .as_u64()
            .unwrap_or(2048)
            .min(2048)
            .into();
    }
}

pub fn prepare(input: &mut Value, tok: &Tokenizer, cache: &mut Cache) -> tokenizers::Result<()> {
    // ponytail: Qwen4 text is counted with Cascade's tokenizer, so its limits are approximate.
    let model = input["model"].as_str().unwrap_or("").to_lowercase();
    if !["nemotron-labs-cascade-3-30b-a3b", "qwen4-35b-a3b"]
        .iter()
        .any(|name| model.contains(name))
    {
        return Ok(());
    }
    // EXO reads only max_tokens and silently ignores the newer name.
    if let Some(limit) = input
        .as_object_mut()
        .and_then(|o| o.remove("max_completion_tokens"))
    {
        input["max_tokens"] = limit;
    }
    sort_tools(input);
    cap_summary(input);
    let mut query = String::new();
    let mut calls = HashMap::new();
    let mut skills = HashMap::<String, usize>::new();
    let mut used = Cache::new();
    for (i, m) in input["messages"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        match m["role"].as_str() {
            Some("user") => {
                query.clear();
                if let Some(text) = m["content"].as_str() {
                    let mut request = text;
                    let mut replacement = None;
                    if let Some((block, rest)) = text.split_once("</skill_content>") {
                        if block.starts_with("<skill_content ")
                            && block.len() >= 512
                            && !block[1..].contains("<skill_content ")
                        {
                            request = rest;
                            if let Some(first) = skills.get(block) {
                                if let Some((header, _)) = block.split_once('>') {
                                    replacement=Some(format!("{header}>Use the identical skill instructions in message {first} above.</skill_content>{rest}"));
                                }
                            } else {
                                skills.insert(block.to_owned(), i + 1);
                            }
                        }
                    }
                    query = request
                        .split("<file ")
                        .next()
                        .unwrap_or("")
                        .trim()
                        .chars()
                        .take(2048)
                        .collect();
                    if let Some(new) = replacement {
                        m["content"] = new.into()
                    }
                }
            }
            Some("assistant") => {
                for call in m["tool_calls"].as_array().into_iter().flatten() {
                    if let Some(id) = call["id"].as_str() {
                        let tool = tool_name(call);
                        let raw = &call["function"]["arguments"];
                        let parsed = raw
                            .as_str()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok());
                        let args = parsed.as_ref().unwrap_or(raw);
                        let select = tool == "read"
                            && args.is_object()
                            && args.get("offset").is_none()
                            && args.get("limit").is_none();
                        calls.insert(
                            id.to_owned(),
                            (
                                tool.to_owned(),
                                if select { query.clone() } else { String::new() },
                            ),
                        );
                    }
                }
            }
            Some("tool") => {
                let id = m["tool_call_id"].as_str().unwrap_or("");
                let (tool, intent) = calls.remove(id).unwrap_or_else(|| {
                    (m["name"].as_str().unwrap_or("").to_owned(), String::new())
                });
                if let Some(text) = m["content"].as_str() {
                    let part = match used.entry((tool, text.to_owned(), intent)) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => {
                            let (tool, text, query) = e.key();
                            let part = match cache.remove(e.key()) {
                                Some(part) => part,
                                None => limit(tok, tool, text, query)?,
                            };
                            e.insert(part)
                        }
                    };
                    if let Some(part) = part {
                        m["content"] = part.clone().into()
                    }
                }
            }
            _ => {}
        }
    }
    if !used.is_empty() {
        *cache = used
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // One token per word or punctuation run. The real tokenizer is a download.
    fn tokenizer(vocab: Value) -> Tokenizer {
        Tokenizer::from_bytes(
            json!({"version":"1.0","added_tokens":[],"pre_tokenizer":{"type":"Whitespace"},
                "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}})
            .to_string(),
        )
        .unwrap()
    }

    fn run(messages: Value, tools: Value) -> Value {
        let tok = tokenizer(json!({"[UNK]":0}));
        let mut input = json!({"model":"mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
            "messages":messages,"tools":tools});
        prepare(&mut input, &tok, &mut Cache::new()).unwrap();
        input
    }

    #[test]
    fn sorts_only_uniquely_named_tools() {
        let tools = |names: &[&str]| -> Value {
            names
                .iter()
                .map(|n| json!({"type":"function","function":{"name":n}}))
                .collect()
        };
        let sorted = run(json!([]), tools(&["read", "bash", "glob"]));
        assert_eq!(sorted["tools"], tools(&["bash", "glob", "read"]));
        let duplicate = tools(&["read", "bash", "read"]);
        assert_eq!(run(json!([]), duplicate.clone())["tools"], duplicate);
    }

    #[test]
    fn passes_the_output_limit_under_the_name_exo_reads() {
        let limit = |model: &str, text: &str| {
            let mut input = json!({"model":model,
                "max_completion_tokens":8192,"messages":[{"role":"user","content":text}]});
            let tok = tokenizer(json!({"[UNK]":0}));
            prepare(&mut input, &tok, &mut Cache::new()).unwrap();
            assert!(input.get("max_completion_tokens").is_none());
            input["max_tokens"].clone()
        };
        let summary = "<template>\n## Objective\n## Next Move\n</template>";
        for model in [
            "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
            "mlx-community/Qwen4-35B-A3B-4bit",
        ] {
            assert_eq!(limit(model, "hello"), 8192);
            assert_eq!(limit(model, summary), 2048);
        }
    }

    #[test]
    fn folds_only_an_identical_repeated_skill() {
        let skill = |body: &str| {
            format!(
                "<skill_content name=\"x\">{}</skill_content>",
                body.repeat(300)
            )
        };
        let user = |text: String| json!({"role":"user","content":text});
        let first = user(skill("hello ") + " first");
        let other = user(skill("other ") + " third");
        let out = run(
            json!([first, user(skill("hello ") + " second"), other]),
            Value::Null,
        );
        assert_eq!(out["messages"][0], first);
        assert_eq!(
            out["messages"][1]["content"],
            "<skill_content name=\"x\">Use the identical skill instructions in message 1 above.</skill_content> second"
        );
        assert_eq!(out["messages"][2], other);
    }

    #[test]
    fn read_searches_unless_a_range_was_requested() {
        let page = (1..=420).fold("Read file a.txt, lines 1-420".to_owned(), |s, i| {
            let line = if i == 386 {
                "CacheInvalidation schedule for alpha"
            } else {
                "placeholder sample repeated text"
            };
            format!("{s}\n{i}: {line}")
        });
        let read = |args: &str| {
            let out = run(
                json!([{"role":"user","content":"where is CacheInvalidation?"},
                    {"role":"assistant","tool_calls":[{"id":"c","function":{"name":"read","arguments":args}}]},
                    {"role":"tool","tool_call_id":"c","content":page}]),
                Value::Null,
            );
            out["messages"][2]["content"].as_str().unwrap().to_owned()
        };
        let found = read("{}");
        assert!(found.contains("\n386: CacheInvalidation schedule for alpha\n"));
        assert!(!found.contains("\n1: "));
        let paged = read(r#"{"offset":1,"limit":420}"#);
        assert!(paged.contains("\n1: ") && paged.contains("Continue with offset: "));
        assert!(!paged.contains("CacheInvalidation"));
    }

    #[test]
    fn caps_every_tool_result_without_splitting_characters() {
        let tok = tokenizer(json!({"[UNK]":0}));
        let text = "시작 ".to_owned() + &"안녕하세요 👩‍💻 x1.\n".repeat(1800) + "LAST ERROR";
        for (tool, cap) in [
            ("bash", 2048),
            ("shell", 2048),
            ("read", 2048),
            ("glob", 1024),
            ("grep", 1024),
        ] {
            assert_eq!(limit(&tok, tool, "short", "").unwrap(), None);
            let part = limit(&tok, tool, &text, "").unwrap().unwrap();
            assert!(tok.encode(part.as_str(), false).unwrap().len() <= cap);
            assert!(part.starts_with("시작 "));
            assert_eq!(
                part.ends_with("LAST ERROR"),
                matches!(tool, "bash" | "shell")
            );
        }
        assert_eq!(limit(&tok, "edit", &text, "").unwrap(), None);
    }

    #[test]
    fn repeated_tool_results_are_not_tokenized_again() {
        let model = "nemotron-labs-cascade-3-30b-a3b";
        let results = |word: &str| {
            json!({"model":model,"messages":[
                {"role":"tool","name":"bash","content":word.repeat(3000)},
                {"role":"tool","name":"grep","content":word}]})
        };
        let tok = tokenizer(json!({"[UNK]":0}));
        let mut cache = Cache::new();
        let mut first = results("a ");
        prepare(&mut first, &tok, &mut cache).unwrap();
        assert_ne!(first, results("a "));

        // Every encode fails without [UNK], so only remembered results can pass.
        let broken = tokenizer(json!({}));
        let mut title = json!({"model":model,"messages":[{"role":"user","content":"title"}]});
        prepare(&mut title, &broken, &mut cache).unwrap();
        let mut again = results("a ");
        prepare(&mut again, &broken, &mut cache).unwrap();
        assert_eq!(again, first);

        // The next request with tool results drops what it did not use.
        prepare(&mut results("b "), &tok, &mut cache).unwrap();
        assert!(prepare(&mut results("a "), &broken, &mut cache).is_err());
        assert_eq!(cache.len(), 2);
    }
}
