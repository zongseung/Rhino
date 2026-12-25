# Modified local edition for EXO Cascade

This is a locally modified copy of Context Mode 2.2.24 by Mert Koseoglu.
Base commit 4478a49af755e5271ed464831a995e78bbb31879 from https://github.com/mksglu/context-mode.
The original Elastic License 2.0 terms in LICENSE apply. No upstream source notices are removed.

The local exo/select.ts adapter calls the original chunkText, rankTexts and
selectChunksInMemory implementations from src/core, using SQLite FTS5 in
memory. It accepts a JSON array of text/query pairs via stdin and emits
candidate source line numbers only. It provides no command execution or
external network service. Numbered OpenCode reads are adapted to complete
lines and brief outlines. Shell results and fallback policy are handled
outside this repository. No MCP tools, telemetry or persistent session
storage are installed by this adapter.

The runtime subset contains this notice, LICENSE, package.json, exo/select.ts
and src/core. Node 24.15 or newer with node:sqlite is required.
