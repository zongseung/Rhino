# Running a split Q4 model

Start with a small context on a trusted, private network. Follow the pinned [upstream pipeline guide](https://github.com/antirez/ds4/blob/2c2efbae63e174619c8a5122666f075d78992153/docs/DISTRIBUTED.md#pipeline-parallelism). Each worker needs the same Flash Q4 weights or a compatible local layer pack. Compare checksums before starting. Keep the coordinator's HTTP API on loopback. The worker protocol needs its own network protection.

## Example placement

All ranges are inclusive. GPU 0 owns the output head. Mac B returns the final hidden state to GPU 0.

| Role | Backend | Layers | Network port |
|---|---|---|---:|
| gpu0 | CUDA 0 | 0:19 | 9911 |
| gpu1 | CUDA 1 | 20:26 | 9912 |
| mac-a | Metal | 27:30 | 9913 |
| mac-c | Metal | 31:34 | 9914 |
| mac-b | Metal | 35:42 | 9915 |

Use the [foreground launcher](../scripts/run-stage.sh) and [deployment guide](operations.md) for a first run. The coordinator API binds to loopback on port 8080. A cumulative response limit of 1,024 tokens applies inside the shared context in the launch example. The remaining context can further limit output.

## Measured profile

The [four-task comparison](../README.md#five-device-results) used the private lab launcher, WSL2 ext4 SSD storage, prefill caps of four CUDA rows and two Metal rows, an independent disk snapshot directory per run, and no speculative verification. The 500,000-token configuration was used with short prompts. The lab allowed up to 131,072 completion tokens at the server, with per-request caps of 256 for the first three tasks and 384 for the last. The largest completion was 232 tokens.

The lab requested 8 GB of Expert storage on each CUDA worker and a 4,096 MiB Rust host cache per CUDA process. Mac A requested 3 GiB, Mac B and C 5 GiB each. Guards or available memory can reduce actual allocations. The public launcher has no host-specific memory guard. Start small and measure the actual slot counts and memory pressure. Match the context across stages.

Both measured runs enabled RIHNO_EXPERT_HEAT, RIHNO_HASH_READ, RIHNO_PREFIX, RIHNO_PP, RIHNO_MIXED_ROWS and RIHNO_METAL_WIDE on their [respective devices](prefill.md). CUDA used DS4_Q4_VMM and the per-device calibrated DS4_ADAPTIVE_MIB_S. The final run also enabled the [staging and paired Metal options](expert-staging.md). The start script leaves VMM, adaptive resizing and snapshot storage off by default. Use the snapshot options below only with private storage and matching cache policy.

## Experiments

Set these variables only on the indicated worker before startup. Unset flags to disable them. Several switches test for presence, so setting them to zero can still enable them.

| Variable | Scope and behavior |
| --- | --- |
| `DS4_HOST_EXPERT_MIB` | CUDA host cache per process. Accepted sizes are 512, 1024, 2048 and 4096 MiB. Two processes at 4096 consume up to 8 GiB plus overhead. |
| `DS4_ASYNC_UPLOAD=1` | CUDA event-based upload for eligible selected Expert transfers. |
| `DS4_NO_RUST_PREFETCH=1` | Disable the one-range lookahead when measuring the cost of speculative reads. |
| `DS4_Q4_CHUNK_RESERVE=1` | Reduce staging headroom for eligible small distributed Q4 chunks. |
| `DS4_Q4_VMM=1` | Experimental compressed KV paging. Use **only** on distributed Flash Q4 slices, one visible CUDA device and one session per process. Other execution paths lack the page growth hooks. |
| `DS4_ADAPTIVE_MIB_S` | With VMM, set to the positive integer transfer rate measured on that GPU. Use chunk size 4 or smaller. Leave unset for fixed allocation. |
| `DS4_Q4_METAL_ROWS=1` | Use the Rust row scheduler for eligible downstream Metal batches. |

The indexed lookup handles 1,024 rows of 512 FP32 values per 2 MiB block. Raw attention buffers remain on the native path. This implementation does not share blocks across sessions or implement copy-on-write.

The final five-device experiment used a private, empty disk snapshot directory on ext4. Add the following options to the coordinator for a dedicated run. Use a new directory for each trust boundary. Snapshots can contain sensitive prompt data.

```sh
--kv-disk-dir "$SNAPSHOTS" --kv-disk-space-mb 16384 --kv-cache-min-tokens 32 \
--kv-cache-cold-max-tokens 500000 --kv-cache-boundary-trim-tokens 2 \
--kv-cache-boundary-align-tokens 32 --kv-cache-continued-interval-tokens 0 \
--kv-cache-reject-different-quant
```

## Interpreting measurements

To build the optional CUDA probes, run `./scripts/build-probes.sh` after preparing CUDA. Measure each link individually with `CUDA_VISIBLE_DEVICES=0 python3 cuda/link-probe.py` and repeat for GPU 1. Use the rounded median MiB/s for the corresponding device.

The five-stage profiler reads coordinator logs with DS4_DIST_DECODE_PROFILE=1 and --debug enabled. See [measurement instructions](prefill.md#profile-five-stage-generation). Compare responses and finish reasons separately from throughput. The [Strata compatibility check](strata.md) is independent of the worker launcher.
