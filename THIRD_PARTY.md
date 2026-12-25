# Source provenance

- The Python overlay contains modified files from [EXO v1.0.71](https://github.com/exo-explore/exo/tree/v1.0.71). See [Apache 2.0](licenses/EXO-Apache-2.0.txt) and the per-file base digests in [upstream.json](upstream.json). Changes cover cancellation, keepalive, request limits, model compatibility, prompt caching, and distributed generation.
- [Context Mode](https://github.com/mksglu/context-mode/tree/4478a49af755e5271ed464831a995e78bbb31879) is included as a runtime subset with a local adapter and reduced package metadata. Its [Elastic License 2.0](context-mode/LICENSE) and [modification notice](context-mode/EXO-NOTICE.md) apply. The REVISION file identifies the local adaptation.
- Codex string helpers are included under [token-budget/vendor/codex](token-budget/vendor/codex). See [origin and changes](token-budget/vendor/codex/ORIGIN), [license](token-budget/vendor/codex/LICENSE) and [notice](token-budget/vendor/codex/NOTICE).
- Model files and MLX binaries are obtained separately and are not distributed here.
