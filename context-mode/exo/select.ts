// Local EXO adaptation of Context Mode 2.2.24, modified 2026-12-25.
// Upstream code and this adapter are distributed with ../LICENSE (Elastic-2.0).
import { chunkText } from "../src/core/index/chunk.ts";
import { selectChunksInMemory } from "../src/core/index/select.ts";
import { rankTexts } from "../src/core/store/fts.ts";
import { REPLACE_TRIGGER_BYTES } from "../src/core/contracts/constants.ts";
import { readFileSync } from "node:fs";

// No executable shell, file paths, MCP or persistent database. Return only
// ordered indexes into the submitted result. Rust checks actual token costs.
function selectRead({text, query}: {text:string,query:string}) {
  if (!query || Buffer.byteLength(text) <= REPLACE_TRIGGER_BYTES) return null;
  const [header,...rows] = text.split("\n");
  const range = /^Read file .+, lines 1-(\d+)$/.exec(header);
  if (!range) return null;
  const n=Number(range[1]);
  if (!n || n>2000 || n>rows.length) return null;
  const lines=rows.slice(0,n);
  if (lines.some((s,i)=>!s.startsWith((i+1)+": "))) return null;
  const words = (query.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [])
    .filter(w=>w.length>1 && w.length<=64 && !/^(can|you|my|the|this|is|please|explain|project|what|how|for|and|with|to|설명해줘|해주세요)$/.test(w))
    .slice(0,24);
  const q=words.join(" ");
  if (!q) return null;
  const chunks=chunkText(lines.join("\n"),"text",640);
  // Fall back to the Rust scorer when FTS5 has no match (e.g. Korean suffixes).
  const scores=rankTexts(chunks.map(c=>c.text),q,"any");
  const matching=chunks.filter((_,i)=>scores[i]>0);
  if (!matching.length) return null;
  // Exact title hits on overview requests need section continuity.
  // Defer these to the native outline renderer rather than dropping sections.
  const broad=/\b(overview|summari[sz]e|explain|introduction|walkthrough)\b|개요|설명|요약|소개/iu.test(query);
  if (broad && /^1: # /.test(lines[0]) && rankTexts([lines[0]],q,"any")[0]>0)
    return {route:"outline"};
  const candidates=[];
  for (const budget of [2304,1536,896,640]) {
    const {text: chosen}=selectChunksInMemory(matching,q,budget,undefined,q);
    const ids=new Set<number>();
    for (const line of chosen.split("\n")) {
      if (!line) continue;
      const i=Number(line.split(":",1)[0])-1;
      if (!Number.isSafeInteger(i) || lines[i]!==line) return null;
      ids.add(i);
    }
    if (ids.size>0) candidates.push([...ids].sort((a,b)=>a-b));
  }
  return {route:"fts5",candidates};
}

const jobs=JSON.parse(readFileSync(0,"utf8"));
process.stdout.write(JSON.stringify(jobs.map(selectRead)));
