# Source provenance

- The Python overlay contains modified files from [EXO v1.0.71](https://github.com/exo-explore/exo/tree/v1.0.71). See [Apache 2.0](licenses/EXO-Apache-2.0.txt) and the per-file base digests in [upstream.json](upstream.json). Changes cover cancellation, keepalive, request limits, model compatibility, prompt caching, and distributed generation.
- [qwen4/exo.patch](qwen4/exo.patch) changes [EXO at a60b9569](https://github.com/exo-explore/exo/tree/a60b95698ca81737d367443674dd5563cbc9559b), under the same license. Its vision type alias comes from [EXO pull request 2609](https://github.com/exo-explore/exo/pull/2609) and its sliced prefill from [EXO pull request 2610](https://github.com/exo-explore/exo/pull/2610).
- `qwen4/exo.sh fetch` downloads the Apache 2.0 output-layer LoRA [Multilingual Fix by LPFchan](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA). It is not distributed here.
- Codex string helpers are included under [token-budget/vendor/codex](token-budget/vendor/codex). See [origin and changes](token-budget/vendor/codex/ORIGIN), [license](token-budget/vendor/codex/LICENSE) and [notice](token-budget/vendor/codex/NOTICE).
- Model files and MLX binaries are obtained separately and are not distributed here.
