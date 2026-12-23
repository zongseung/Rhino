# Shared code prefixes and distributed prefill

The opt-in policy adapts the full-block rule in [vLLM automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) and the microbatch sizing in [vLLM pipeline parallelism](https://docs.vllm.ai/en/latest/configuration/optimization/). Rhino uses its own [Rust implementation](../prefill/src/lib.rs) and the pinned ds4 snapshot format. Each checkpoint holds a complete distributed state. There is no shared GPU block pool across users.

## Coordinator

Build fresh trees using [the build guide](../README.md#build-and-test). Existing binaries are unaffected. All four switches default to off. Use an isolated test route, one session and a private cache directory per trust domain, model digest, build, layout and KV format. A directory shared between users can leak prompt data. Leave the production route alone during long validation.

* Set `RIHNO_PREFIX=1` on the coordinator. Use Flash Q4, OpenAI text chat, one distributed session without batching, and the disk options below. Existing visible-reasoning and Responses snapshots keep ds4's protocol handling.
* Set `RIHNO_PP=1` on the coordinator to size a short prompt or restored suffix by the active stage count. The cap is the smaller of the configured limit and the ceiling of remaining tokens divided by stages, with a two-row floor where possible. A long cold prefill keeps its configured cap. Disabling the ds4 pipeline takes precedence.
* Set `RIHNO_METAL_WIDE=1` on **every** downstream Mac with `DS4_Q4_METAL_ROWS=1`. The [Metal patch](../patches/metal-wide.patch) accepts up to 16 rows on the wire for the selected Q4 streaming path. Rust commits them in order using single-row graph calls. Native batches still enforce the local graph cap. Network buffers grow with packet size.
* Set `RIHNO_MIXED_ROWS=1` on the coordinator when the CUDA and Metal graph caps differ. The [snapshot patch](../patches/mixed-rows.patch) allows Flash Q4 workers with scratch capacities of 2, 4 or 8 rows to share one checkpoint. The layer payload reader already ignores this field. Context, raw and compressed capacities, window, layer count, head dimensions, token count and live rows must still match. Without this switch, a mixed route can generate successfully while every disk save fails with `distributed KV shards use different layouts`.

Test the layout guard on macOS after preparing the Metal tree.

```sh
cc -std=gnu11 -O2 -Itarget/ds4-metal -Wl,-dead_strip prefill/test-layout.c -o target/test-layout
target/test-layout
```

Example coordinator options for a short validation run with a fresh, private directory. Supply the usual model, route, context and worker flags separately.

```sh
--kv-disk-dir "$CACHE" --kv-disk-space-mb 16384 \
--kv-cache-min-tokens 128 --kv-cache-cold-max-tokens 500000 \
--kv-cache-boundary-trim-tokens 2 --kv-cache-boundary-align-tokens 1 \
--kv-cache-continued-interval-tokens 0 --kv-cache-reject-different-quant
```

For A, B and C with the same code and three different questions, B may need to process the code again. Its exact token overlap with the previous live timeline suggests one 128-token-aligned save point. The planner respects the configured alignment, length ceiling, minimum and already restored length. It leaves at least one token to evaluate. The engine syncs up to that point, saves through the existing snapshot path, then syncs the suffix. C can restore the checkpoint if it remains on disk. A planned checkpoint earns no cache credit. A tokenization mismatch on a plain disk restore invalidates the session and restarts prefill. Full snapshots and eviction writes can cost more time than they save, especially near the disk limit.

## Measure

1. Start an isolated route with fresh cache storage for each configuration. First use the current chunk size and all switches off. Then enable prefix learning only, then pipeline sizing. Repeat with a fixed Expert budget and both CUDA stages configured for 4 and 8 rows while keeping the Mac graph caps small. Enable wide packets before sending more rows than a Mac's graph cap. Check free memory and allow six routed experts per CUDA row. The adaptive cache floor of 24 slots was designed for at most four rows.
2. Run `python3 scripts/bench-prefix.py --port "$PORT"` once on the control and add `--require-hit` for prefix runs. Compare answers, prompt counts, cached counts, time to first visible text and total time. Match the planned boundary in B's logs against the actual restored count in C. Inspect swap, peak device memory, snapshot bytes and failures. Test cancellation and the next request before promotion.
3. The Rust fixture models 4,111 tokens with 4,099 in common. It schedules a checkpoint at 4,096. A successful restore would leave 15 tokens, split into five 3-row chunks with five stages and cap 8. This is scheduling arithmetic. Hardware speedup, greedy equivalence, and long-context stability need a separate run.

### Repeated-digit regression

Use a fresh coordinator and empty cache directory for each command. Keep the same Q4 weights and pipeline layout. The direct control exits with an error when the answers are wrong.

```sh
python3 scripts/bench-prefix.py --port "$PORT" --compact --direct --require-hit
python3 scripts/bench-prefix.py --port "$PORT" --compact --require-hit
python3 scripts/test_bench_prefix.py
```

The compact fixture uses nine functions and calls f1, f2, f3, f4 and f1 again with argument 7. The runner checks visible answers, stop reasons, 141 prompt tokens, a cold start and optional cache hits. The default coding test enables thinking with a 160-token completion budget, including reasoning. The direct control uses the original short budget. The first visible answer can take longer with thinking enabled. Compare latency within one mode.

On one Flash Q4 run with two CUDA and three Metal stages, shared checkpoints, dynamic prefill and CUDA cap 4, the direct control returned 9 five times. The reasoning run returned 8, 9, 10, 11 and 8 with 0, 0, 128, 128 and 139 cached tokens. The first prompt also produced 9 in a cold single-GPU run. Check full logits and uncached output before attributing a repeated answer to a restored snapshot. These results apply to this short fixture only.

### Optional CUDA and Metal agreement test

The Metal preparation script also writes `target/ds4-metal/dense-cuda-q8.metal`. To test Flash Q4 with the CUDA Q8 activation path, set the following on each Mac before starting its worker. Resolve the path locally on each machine.

```sh
export DS4_METAL_DENSE_SOURCE="$PWD/target/ds4-metal/dense-cuda-q8.metal"
test -s "$DS4_METAL_DENSE_SOURCE" || exit 1
```

This rounds activations in selected dense Q8 matrix-vector kernels to the same 32-value grid used by CUDA. It targets agreement with that backend. It does not establish higher precision against a floating-point reference. Leave the variable unset for the stock kernels. Use a new cache directory when changing arithmetic.

For repeated edits, try `--kv-cache-boundary-trim-tokens 2 --kv-cache-boundary-align-tokens 32` with the compact fixture. The initial 141-token prompt then saves 128 tokens before the first edit. An exact repeat may need to recompute more tokens. Compare against alignment 1 and record the number of generated tokens since different arithmetic can change reasoning length.

## BF16 and FP16 storage probe

The [probe](../patches/precision-probe.patch) runs only in a standalone CPU build. The normal ds4 CPU writer already rounds compressed KV to half precision. The probe intercepts values before that rounding, after model-specific compression and quantization. It compares unrounded FP32 storage with FP16 and round-to-nearest-even BF16, leaving raw KV and the indexer unchanged. It uses real Q4 attention weights and deterministic synthetic residuals. Each test measures one subsequent attention output. These are local relative L2 errors, with no generation or throughput measurement.

```sh
scripts/build-strata-stage.sh "$STRATA" "$DS4" target/precision precision
for layer in 27 28; do
  for n in 128 256; do
    DS4_THREADS=2 target/precision/stage-precision "$MODEL" precision "$layer" "$n"
  done
done
```

| Layer | Tokens | FP16 KV | BF16 KV | FP16 output | BF16 output |
|---|---:|---:|---:|---:|---:|
| 27 | 128 | 2.40095e-05 | 4.47737e-04 | 1.74755e-07 | 3.84380e-04 |
| 27 | 256 | 3.68012e-05 | 6.17018e-04 | 2.17704e-07 | 6.45543e-04 |
| 28 | 128 | 4.72745e-05 | 3.84580e-04 | 1.34719e-03 | 2.54051e-03 |
| 28 | 256 | 4.85128e-05 | 3.82468e-04 | 1.49002e-03 | 2.89075e-03 |

The probe does not change deployed storage, GPU kernels or checkpoint formats.

### Profile five-stage generation

Start an isolated, single-request coordinator with `--debug` and `DS4_DIST_DECODE_PROFILE=1`. Capture the entire coordinator log beginning at process start. Use identical inputs, sampling, output ceilings and request order for each fresh run. Keep raw logs private.

```sh
python3 scripts/decode-profile.py "$COORDINATOR_LOG"
python3 scripts/test_decode_profile.py
```

The report joins single-token worker events to coordinator spans by request and position. It excludes prompt positions and reports the coordinator's local time and four worker evaluations per generated token. Downstream waits overlap later stages. The residual includes network transfers, scheduling and clock differences between machines. It can be negative in individual samples. The last decode clock in each request is cumulative. Throughput uses the sum of generated tokens divided by the sum of these clocks and excludes prompt processing. Compare displayed text, termination and token counts separately.

When the final worker returns hidden states, the profiler adds the coordinator's `output_head` measurement to GPU 0. When the final worker returns logits, its evaluation already includes that work. Check the reported output owner against the active route.

For a short-context experiment with Flash Q4, enable `RIHNO_EXPERT_HEAT=1` on both CUDA stages. On each Mac use `DS4_METAL_Q4_SELECTED_OVERLAP_SHARED=1` with a guard-limited Expert allocation. Treat the cache size as a target and check the actual slot count after allocation. The measured tiered configuration requested 8 GiB per CUDA worker, 3 GiB on Mac A and 5 GiB on B and C. The adaptive configuration additionally passed the measured per-device host transfer rate to `DS4_ADAPTIVE_MIB_S`. These short requests do not establish how much memory will remain at long context.

### Optional CUDA expert reads

Set `RIHNO_HASH_READ=1` on the Linux CUDA coordinator to try early SSD reads for layers 0 through 2 during single-token decode. Flash Q4 supplies the six selected experts per layer through its token lookup table. The reader skips resident entries and stages missing weight parts in host memory. Budget up to 244 MiB per participating thread. The normal loader handles missed or failed reads. The reader joins after layer 2 or on failure. Check `rihno: hash read` samples for parts read and consumed, then compare elapsed decode time with the option unset.

```sh
c++ -std=c++17 -pthread cuda/hash_test.cpp -o target/hash-test
target/hash-test
```
