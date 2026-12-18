# Rihno

**Run one mixture-of-experts request across NVIDIA GPUs and Apple Silicon.**

Rihno is a research project built on [DwarfStar (ds4)](https://github.com/antirez/ds4/tree/2c2efbae63e174619c8a5122666f075d78992153). We study how to fit DeepSeek V4 Flash Q4 on machines with 16 GB per device, and how much time each cache saves when a coding assistant revisits the same prompt.

The repository contains Rust libraries, CUDA and Metal integration patches, and small hardware probes. Bring your own weights, storage, and private network. The original lab orchestrator and machine configuration are excluded.

## One request, five devices

```text
                        WSL2                            macOS
                ┌─────────────────────┐     ┌─────────────────────────────────┐
Client ───────► │ GPU 0 ────► GPU 1   │ ──► │ Mac A ───► Mac C ───► Mac B     │
                │  0–16       17–26   │     │ 27–30      31–34      35–42     │
                └────▲────────────────┘     └─────────────────────────┬───────┘
                     └────────────── output to coordinator ───────────┘
```

Two RTX 5060 Ti cards share a host with 32 GB of RAM. Three M4 Mac minis each have 16 GB of unified memory. GPU 0 coordinates the request. Each process evaluates a contiguous layer range, retains local state, and passes activations along the pipeline. The final Mac owns the output layer. Each generated token depends on all five stages.

| Component | What it does |
| --- | --- |
| [Rust I/O](io/src) | Splits large positioned reads across four threads, caches Q4 Expert parts and prefetches one range at a time. |
| [CUDA](patches/cuda.patch) | Stages Expert uploads with events and adds block lookup for indexed compressed attention. [CUDA VMM](cuda/q4-pages.h) maps compressed KV storage as the sequence grows. |
| [Metal](metal/src/lib.rs) | Rust orders downstream rows and computes their offsets. The [adapter](patches/metal.patch) calls ds4's existing Metal execution path. |
| [Cache policy](io/src/budget.rs) | An opt-in experiment resizes CUDA Expert storage using pending KV demand, free memory and sampled transfer bandwidth. |
| [Server](patches/server.patch) | Adds a per-request generation ceiling. Prefix reuse uses ds4's distributed disk snapshots. |

## Build and test

Rust 1.89 or newer on macOS or Linux is enough for the CPU tests. The Rust workspace has no third-party crate dependencies.

```sh
git clone https://github.com/zongseung/Rihno.git
cd Rihno
cargo test --workspace --release --locked --offline
cargo build --workspace --release --locked --offline
```

For native binaries, clone upstream once per host. The preparation script extracts the pinned commit into a new directory under `target/`. It leaves the upstream checkout untouched. Use the default Cargo target directory.

```sh
git clone https://github.com/antirez/ds4.git ../ds4
```

**Apple Silicon** requires the macOS development tools and Metal.

```sh
./scripts/prepare.sh metal ../ds4
make -C target/ds4-metal -j2 ds4 ds4-server
```

**Linux or WSL2 with NVIDIA** requires a CUDA toolkit supporting your GPU, the driver development libraries, a C++17 compiler and GNU Make. The example targets the two RTX 5060 Ti cards.

```sh
export CUDA_HOME=/usr/local/cuda
./scripts/prepare.sh cuda ../ds4
make -C target/ds4-cuda -j2 CUDA_ARCH=sm_120 ds4 ds4-server
./scripts/build-probes.sh
CUDA_VISIBLE_DEVICES=0 ./target/page-test
CUDA_VISIBLE_DEVICES=0 python3 cuda/link-probe.py
```

To repeat the cache replay, pass the rounded median MiB/s from the link probe. The example value below came from GPU 0. Run the probe again for each GPU. The replay makes real CUDA transfers and uses synthetic KV pressure.

```sh
CUDA_VISIBLE_DEVICES=0 ./target/replay 22798
```

See the [pipeline guide](docs/pipeline.md) for worker roles, cache settings and measurement limits.

## Live memory monitor

[Install the TypeScript dashboard with curl](monitor/README.md). From Mac A, compare both GPUs and the three Macs, inspect each layer range and follow prefill progress. The read-only Python collector supports SSH probes and lab sample files. It binds to loopback and runs independently of the inference server.

## Optional local gateway

The [gateway guide](gateway/README.md) shows how to issue, expire and revoke access to the loopback API. NGINX streams chat responses. Redis stores only short-lived session digests and expiry metadata. KV and Expert data stay with the inference workers. Sessions control API access only. Shared engine state still requires a trusted environment.

## What we measured

One five-device coding trial sent a Python binary search request A, a different Rust request B, then A again. A had 42 input and 24 output tokens. The two builds returned matching text and token counts for all three requests.

| Request | Time to first text, baseline → paged KV + snapshots | Decode tok/s | Total seconds |
| --- | ---: | ---: | ---: |
| First A | 11.79 → 15.56 s | 1.73 → 1.83 | 25.10 → 28.15 |
| B | 6.39 → 6.45 s | 1.70 → 1.76 | 9.33 → 9.29 |
| Repeated A | 10.90 → 1.42 s | 1.78 → 2.03 | 23.83 → 12.76 |

The repeated request restored 40 of 42 prompt tokens. The first request took longer. These prompts were too short to exercise the long-context indexed attention path. The baseline had already served one short request, and GPU 1's Expert cache target changed from 7 to 6 GiB. Treat the numbers as observations from one run per configuration. Exact token-ID equivalence, sustained throughput and multi-user performance remain open.

**500,000 tokens is a configured limit.** The long-context test reserves 16 output tokens after 499,984 input tokens. Validation requires completed generation, correct usage and recall at three positions. That result is pending.

**Dynamic cache allocation remains experimental.** In a separate four-seed CUDA replay, mean elapsed time rose from 62.20 to 65.62 ms on GPU 0 and from 1,366.04 to 1,382.15 ms on GPU 1. Fixed allocation is the default.

## Contributing

Useful experiments include matched cold and warm runs, per-stage latency traces, and checking whether retaining frequently used Experts during a resize reduces transfer time. Include hardware, revision, layer ranges, cache budgets, input and output lengths, and repetitions. Remove model files, private prompts, hostnames, addresses and credentials from reports.

## Attribution

The patches target [DwarfStar revision 2c2efba](https://github.com/antirez/ds4/tree/2c2efbae63e174619c8a5122666f075d78992153). Its [MIT notice](third_party/ds4-LICENSE) applies to upstream material. No separate license has been selected for original Rihno code. Model weights are distributed separately by their respective providers.
