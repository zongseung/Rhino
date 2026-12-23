# Rhino

Run one DeepSeek V4 Flash Q4 request across two NVIDIA GPUs and three Apple Silicon Macs. Each stage holds a contiguous layer range, maintains local attention state and passes hidden activations to the next stage. GPU 0 computes the output logits.

**2.3893 tokens/s** on four greedy coding tasks, up **5.97%** from 2.2548 tokens/s. All four responses matched the reference text, token counts and finish reasons. The 3 tokens/s target remains open.

[Install](#build-and-test) · [Run five stages](#start-the-pipeline) · [Monitor](#install-the-monitor) · [Operations](docs/operations.md) · [Results](#five-device-results)

## Upgrading from Rihno

Update an existing checkout with `git remote set-url origin https://github.com/zongseung/Rhino.git`. The monitor command is now `rhino-monitor`. For existing SSH aliases use `--ssh-prefix rihno`. Engine environment variables with the `RIHNO_` prefix and native symbols retain their original spelling for compatibility with deployed CUDA and Metal workers.

## One request, five devices

| Stage | Hardware | Layers | Work |
|---|---|---|---|
| GPU 0 | RTX 5060 Ti 16 GB | 0–19 | Coordinator, first stage and output head |
| GPU 1 | RTX 5060 Ti 16 GB | 20–26 | CUDA worker |
| Mac A | M4 Mac mini 16 GB | 27–30 | Metal worker and monitor host |
| Mac C | M4 Mac mini 16 GB | 31–34 | Metal worker |
| Mac B | M4 Mac mini 16 GB | 35–42 | Returns hidden states to GPU 0 |

The GPUs share a 32 GB Windows host running WSL2. Each Mac has 16 GB unified memory. The reference setup streams routed Expert weights from local SSDs. Rust manages I/O, caching and row scheduling. [DwarfStar (ds4)](https://github.com/antirez/ds4/tree/2c2efbae63e174619c8a5122666f075d78992153) runs the distributed engine with CUDA and Metal patches. The [Strata experiments](docs/strata.md) are optional.

## Five-device results

The earlier baseline and final run used the same ordered prompts and model, one request at a time, temperature zero and thinking off. The final run enabled direct SSD reads into pinned buffers on GPU 0 and shared gate/up input loads in Mac B's six-expert kernel. Speculative verification was disabled.

| Coding task | Input | Output | Baseline tok/s | Final tok/s |
|---|---:|---:|---:|---:|
| Binary search | 66 | 68 | 2.230 | 2.388 |
| Run-length encoding | 56 | 88 | 2.380 | 2.497 |
| Stable deduplication | 50 | 44 | 2.274 | 2.386 |
| Implement the profiler's `summarize` function | 176 | 232 | 2.214 | 2.352 |
| **Total** | **348** | **432** | **2.2548** | **2.3893** |

| Metric | Baseline | Final |
|---|---:|---:|
| Server decode time | 191.594 s | 180.807 s |
| Mean time to first text | 22.53 s | 22.36 s |
| Total client time including prefill | 296.92 s | 284.56 s |
| GPU 0 mean time per token including output | 186.17 ms | 159.22 ms |
| Mac B mean time per token | 114.99 ms | 114.81 ms |

Throughput is total output tokens divided by total server decode time. GPU 0 accounted for most of the observed improvement. Mac B's mean time barely changed. Both options were enabled together, with one run per configuration. The timing was collected before removing an unused prediction experiment.

The final answers passed 300 Python cases, six profiler unit tests, five saved-log comparisons and 15 function contract checks. This small sample does not establish general coding accuracy or raw token-ID and logits equivalence. **500,000 tokens was a configured context limit.** The longest measured input here was 176 tokens. Long-context recall and concurrent serving remain unverified.

## Build and test

Use a fresh checkout on each machine. You need Git, Bash, patch, tar, Make and Rust 1.89 or newer. The Rust workspace has no external crate dependencies. Python 3.10+ runs the development tests. Supply your own compatible Flash Q4 GGUF, local SSD storage and private network. The lab GGUF was about 153 GiB. Allow additional space for builds and optional snapshots. No weights, private host configuration or raw benchmark logs are included.

```sh
git clone https://github.com/zongseung/Rhino.git
cd Rhino
cargo test --workspace --release --locked --offline
cargo build --workspace --release --locked --offline
git clone https://github.com/antirez/ds4.git ../ds4
```

The [preparation script](scripts/prepare.sh) extracts the pinned ds4 commit from that clone. Use Cargo's default target directory. It refuses to overwrite a prepared tree. Use a new checkout when upgrading.

**On each Apple Silicon Mac** with Xcode command line tools and Metal, run the following from the repository root.

```sh
./scripts/prepare.sh metal ../ds4
make -C target/ds4-metal -j2 ds4 ds4-server
```

**On the Linux or WSL2 CUDA host** install a compatible NVIDIA driver, CUDA toolkit, GNU Make and a C++17 compiler. Use the actual toolkit path. The example targets RTX 5060 Ti GPUs.

```sh
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
./scripts/prepare.sh cuda ../ds4
make -C target/ds4-cuda -j2 CUDA_ARCH=sm_120 ds4 ds4-server
```

## Start the pipeline

The [stage launcher](scripts/run-stage.sh) runs one foreground process. It assumes private, directly reachable addresses. Set `MODEL` to an absolute local GGUF path, `COORD` to the CUDA host's private address and `LOCAL` to each worker's private address. Keep the same context on every stage. The launcher starts with an 8,192-token context and a 1 GB Expert cache target per process. These smoke-test settings differ from the measured profile.

Run each line in its own configured shell on the named machine. Append `--dry-run` to inspect the arguments before loading weights.

```sh
# WSL2, first terminal
RIHNO_TUNED=1 ./scripts/run-stage.sh gpu0
# WSL2, second terminal
./scripts/run-stage.sh gpu1
# Mac A
./scripts/run-stage.sh mac-a
# Mac C
./scripts/run-stage.sh mac-c
# Mac B
RIHNO_TUNED=1 ./scripts/run-stage.sh mac-b
```

Wait for `complete route ready` ending in `local output`. On the coordinator, check both model discovery and a short generation.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Return only the answer: 2+2="}],"temperature":0,"max_tokens":16,"think":false}'
```

See [operations](docs/operations.md) for ports, host setup, updates and rollback. See the [pipeline guide](docs/pipeline.md) for memory budgets and the measured configuration.

## Install the monitor

Run the dashboard on Mac A with Python 3.9+ and curl. Set up the three SSH aliases in the [monitor guide](monitor/README.md) first. This command installs only the dashboard and its read-only collector.

```sh
curl -fsSL https://raw.githubusercontent.com/zongseung/Rhino/main/monitor/install.sh -o rhino-install.sh
sh rhino-install.sh
"$HOME/.local/bin/rhino-monitor" --live
```

Open [the local dashboard](http://127.0.0.1:8787/). The optional [NGINX and Redis gateway](gateway/README.md) adds expiring API sessions. Keep the API, monitor and gateway on loopback. Only trusted clients should share a model process and prefix snapshots.

## Development

- [Rust I/O](io/src) and [routed Expert staging](docs/expert-staging.md)
- [Prefix reuse, prefill and profiling](docs/prefill.md)
- [Experimental greedy verification](docs/verification.md)
- [Strata compatibility](docs/strata.md) and [stage comparisons](docs/strata-stages.md)

Include hardware, revisions, layer ranges, cache budgets, input and output lengths and repetitions with performance reports. Remove prompts, hostnames, addresses, credentials and model data before sharing.

## Attribution

Upstream code retains the [ds4 MIT notice](third_party/ds4-LICENSE) and the [Strata MIT notice](third_party/strata/LICENSE). See the monitor guide for design and font notices. No separate license has been selected for original Rhino code. Obtain model weights and their terms from the provider.
