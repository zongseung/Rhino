# DeepSeek V4 Flash Q4 verification workers

This harness exercises a short sequence on all 43 blocks. The model reader is the [patched Strata reader](strata.md). The Rihno FFN implementation uses Strata dequantizers on CPU or row kernels on CUDA and Metal. The CPU bridge in [attention.c](../strata/attention.c) uses DwarfStar's Flash attention, compression, KV cache, hyper-connections and normalization. The production server is a separate process with separate KV state.

## Build

Use the same pinned source trees as the [FFN comparison](strata.md). Set STRATA, DS4 and MODEL to local paths. Build each target on the relevant host. The CUDA build targets the RTX 5060 Ti. For Metal, use macOS 15 or later and start the worker in the build directory so it can open dot.h. The Linux direct-read option requires a local filesystem that supports O_DIRECT. It uses aligned reads for large tensors to reduce page cache competition during concurrent validation.

```sh
scripts/build-strata-stage.sh "$STRATA" "$DS4" target/stages cpu
scripts/build-strata-stage.sh "$STRATA" "$DS4" target/stages metal
RIHNO_DIRECT_READ=1 scripts/build-strata-stage.sh "$STRATA" "$DS4" target/stages cuda
```

## Attention check

On a shard that contains blocks 27 and 28, compare sequential execution with a batched prefill and one decode update. This uses deterministic synthetic residuals and real attention weights. The runner checks every output vector, the KV row counts and rejection of a duplicate position. Both paths use the pinned CPU backend. This checks consistency between those paths.

```sh
for layer in 27 28; do
  for n in 4 127 128; do
    DS4_THREADS=2 target/stages/stage-cpu "$MODEL" check "$layer" "$n"
  done
done
```

## Full pass

[compare-stages.py](../scripts/compare-stages.py) accepts a trusted JSON array of worker commands. These commands run with the caller's privileges. Keep personal configurations, raw outputs and model files outside source control. Set up SSH aliases separately and keep host key checking enabled. A single CPU reference using a complete model can use the following configuration.

```json
[{"layers":[0,42],"argv":["/path/stage-cpu","/path/model.gguf","worker","0","42"]}]
```

For the five-device test, specify five commands covering inclusive ranges 0–16, 17–26, 27–30, 31–34 and 35–42. Pin CUDA_VISIBLE_DEVICES to 0 and 1 on the two Linux workers. Use stage-metal on the three Macs and pass each command its assigned range and local model path. Each worker reads one tensor bundle at a time. Use the same split and stage-cpu everywhere for a control with matching CPU architectures. No service port is needed.

```sh
python3 scripts/compare-stages.py /path/cpu.json target/ref
python3 scripts/compare-stages.py /path/split-cpu.json target/control
python3 scripts/compare-stages.py /path/mixed.json target/gpu --reference target/control
```

The prompt consists of BOS followed by the five tokens for “The capital of France is”. Each step transfers a 4 × 4,096 FP32 residual across four boundaries through the coordinator. The last stage returns 129,280 logits at the two prediction positions. The harness selects greedy IDs and feeds the first one back for the second prediction. It compares final residuals and logits at a relative L2 tolerance of 0.001 and checks greedy IDs exactly. It writes tensors to private per-run directories. Nonzero exit denotes a failure, including an exceeded tolerance even when greedy IDs agree.

The workers handle at most 256 input positions per invocation. The test does not assess throughput of the production server, a 500K context, EOS accuracy on longer generations, peak memory under concurrency, or fully GPU-resident attention. The mixed and CPU runs share orchestration and attention code. This test alone cannot establish correctness against an independent model implementation.

## Lab results for Flash Q4

The attention comparison on Mac A covered blocks 27 and 28 at 5, 128 and 129 positions. The maximum measured relative L2 error was zero in these six checks. At position count 129 the raw window held 128 rows. Block 27 had one compressed row. Block 28 had 32 compressed rows and 32 index rows. No test here exercised index pruning beyond 512 candidates.

The five stages processed seven positions with four FP32 boundaries each, or 1,835,008 bytes of residual payload. All runs selected IDs 11111 and 16, which decode to “ Paris.” The initial Metal run exceeded the numeric tolerance. Explicitly disabling floating-point contraction in the Metal shader made all 22 matrix-vector operations match their CPU counterparts in a block 35 diagnostic. The resulting full run matched all seven final residual vectors and both logit vectors byte for byte against the CPU workers on the same hosts. A single x86 CPU worker gave the same two IDs but failed the numeric tolerance. Its largest relative L2 difference was 0.04066 for residuals and 0.01499 for logits. The source of that cross-host difference remains unisolated.

The final mixed run took 47.25 seconds excluding startup, including 6.73 seconds for the one subsequent decode step. The lab was concurrently running a separate long-context server. The stage code streams weights per position and prioritizes reproducibility. Do not use these timings to predict serving throughput.

## Experimental prefix verification

The `trial-worker` mode is separate from the serving API. Build fresh workers with the same commands above. Use the existing private worker configuration with the subcommand `trial-worker` in place of `worker`. Generate a reference with ordinary single-position workers first, then use a new output directory.

```sh
DS4_THREADS=2 target/stages/stage-cpu "$MODEL" trial 27 127
DS4_THREADS=2 target/stages/stage-cpu "$MODEL" trial 28 127
python3 scripts/test_trial.py
python3 scripts/compare-stages.py trial.json verification --trial --reference serial
```

A trial contains up to four consecutive inputs with one shared prefix. Each layer retains a private copy of the rolling window, compressor KV and compressor score arrays per position. The pinned ds4 CPU implementation appends compressed rows. Trial rows occupy the unused tail and stay invisible until their counts are published. The visible prefix remains read-only. A layer admits one pending round and rejects stale decisions. Position, layer and round are session-local. The scratch allocation for a 128-row raw window is 768 KiB per C128 layer per candidate and 336 KiB per C4 layer per candidate.

The coordinator checks each proposed token against the preceding greedy result, stopping at EOS or the first mismatch. It publishes only after every worker acknowledges the same round and final position. A disconnected or inconsistent group is discarded in full. This protocol has no crash recovery. The test deliberately uses discarded predictions to exercise a known match and mismatch. It measures correctness only. Attention runs on the CPU and the last worker computes each row's logits. The production CUDA output path still needs a multi-position verifier.

The design draws on [FlowSpec](https://arxiv.org/html/2507.02620v1) for pruning and [DeepSeek-V4 tree speculation](https://arxiv.org/html/2609.24698v1) for isolated compressed state. This first implementation verifies a single chain. A real branching tree will need separate compressed tails for concurrent branches.
