# Greedy verification on a mixed route

Build all coordinators and workers from the same revision with the [normal preparation steps](../README.md#build-and-test). The optional protocol uses work bits 0x10 and 0x20. Older workers can reject them. Leave `RIHNO_VERIFY` unset for the baseline. Set `RIHNO_VERIFY=1` only on the Linux CUDA coordinator to try the experiment. Use Flash Q4 with SSD streaming, GPU 0 output, one synchronous stream and CUDA capacity of at least four rows. The tested Mac workers used the selected-row adapter with `RIHNO_METAL_WIDE=1` and capacity two. Keep requests greedy, with thinking and tools off, normal EOS, no custom stops and zero presence penalty. As an ablation, set `RIHNO_PAIR_ONLY=1` for at most one extra token. Unset it to restore the adaptive width.

The [Rust proposer](../io/src/spec_model.rs) looks for a suffix of up to 12 IDs in the latest 8192 committed IDs plus the current greedy token. It requires at least 75% agreement among up to 16 matches, with extra support for short suffixes. Starting at position 131072 it requires at least four matching IDs. At 262144 positions, or with fewer than eight remaining positions after the current token, the proposal is capped at one extra ID. These are experimental heuristics. No additional neural weights are loaded.

The first token in every packet comes from the target model. Prefill retains ds4's CUDA batch path with unique routed-expert slots. During verification, [the CUDA wrapper](../patches/verify-cuda.patch) evaluates each row through the normal decode kernels, as does the selected-row adapter on Metal. The packet crosses each network hop once per attempt. An earlier experiment using the CUDA prefill kernels during verification changed a generated coding answer, including its p95 calculation. GPU 0 calls its output head for each returned hidden state. The score after row i verifies row i+1. Only the contiguous matching prefix can reach the normal stream loop. Batched arithmetic can differ from single-row arithmetic, so a new model or kernel needs its own equality checks.

Each stage retains one device-local backup covering the affected raw ring rows, compressor and index states. The append-only stores roll back by count. On rejection the coordinator sends a replay of the accepted prefix with the next request number, the saved position and the original prefix hash. A failed transition ends the request. The next ordinary round retires the undo point. A backup lives until the session is freed and can be reused across rounds.

Run the local checks and inspect a complete single-stream coordinator log.

```sh
cargo test --workspace --offline
mkdir -p target
cc -std=c11 -Wall -Wextra -Werror spec/test-round.c -o target/test-round
target/test-round
cc -std=c11 -Wall -Wextra -Werror spec/test-verify.c -o target/test-verify
target/test-verify
python3 -IS scripts/test_verify_profile.py
python3 scripts/verify-profile.py coordinator.log
```

The coordinator test forces full and partial acceptance, allocation failure and failed replay. The rollback test uses host tensors to exercise ring wrap, compressor restore, hash and sequence mismatch, and duplicate replay. The profiler counts only extra candidate IDs as proposals. Its verification time includes normal work on the first row, failed candidates and replay. Decode throughput uses total emitted tokens divided by the sum of each request's final cumulative decode time. Keep TTFT separate and validate generated code independently. No long-context speedup has been established.

## Five-device coding check

On two 16 GB RTX 5060 Ti cards and three 16 GB M4 Mac minis, a single greedy pass over three Python functions and the project profiler task gave the following results. The layer intervals were 0–19, 20–26, 27–30, 31–34 and 35–42. GPU 0 also ran the output head.

| Route | Tokens | Decode seconds | Tokens/s | Responses matching baseline |
|---|---:|---:|---:|---:|
| Ordinary decode | 432 | 191.594 | 2.255 | Reference |
| Original batched verifier | 442 | 224.999 | 1.964 | 3/4 |
| Per-row verifier | 432 | 216.258 | 1.998 | 4/4 |

The per-row verifier accepted 29 of 52 extra proposals and replayed 20 positions in 17 rounds. It passed the same 300 short checks, six profiler tests, five stored profiles and 15 contract checks as the reference. The experiment remains disabled by default. This small comparison checks response text, lengths and stop reasons. It does not establish bitwise equality of logits or long-context accuracy.
