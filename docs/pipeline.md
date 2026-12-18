# Running a split Q4 model

Start with a small context on a trusted, private network. Follow the pinned [upstream pipeline guide](https://github.com/antirez/ds4/blob/2c2efbae63e174619c8a5122666f075d78992153/docs/DISTRIBUTED.md#pipeline-parallelism). Each worker needs the same Flash Q4 weights or a compatible local layer pack. Compare checksums before starting. Keep the coordinator's HTTP API on loopback. The worker protocol needs its own network protection.

## Example placement

Each range is inclusive. Give each process a distinct reachable listener and lock file. The layer split below reflects one machine with very different PCIe link bandwidths. Measure your own links before adopting it.

| Host | Executable | Device selector | Role | Layers |
| --- | --- | --- | --- | --- |
| WSL2 | ds4-server | CUDA_VISIBLE_DEVICES=0 | coordinator | 0:16 |
| WSL2 | ds4 | CUDA_VISIBLE_DEVICES=1 | worker | 17:26 |
| Mac A | ds4 | Metal | worker | 27:30 |
| Mac C | ds4 | Metal | worker | 31:34 |
| Mac B | ds4 | Metal | worker | 35:output |

Set `MODEL` to the local GGUF path, `COORD` and `LOCAL` to reachable private IPs, and `PORT` to a unique worker port. Set `CACHE` to a local Expert cache budget such as `1GB`. Run from the respective prepared build directory. These examples assume direct TCP reachability. Configure routing separately for WSL2 or tunnels.

```sh
# GPU 0
DS4_LOCK_FILE="$PWD/gpu0.lock" CUDA_VISIBLE_DEVICES=0 ./ds4-server \
  --cuda -m "$MODEL" --ctx 8192 --prefill-chunk 4 --ssd-streaming --ssd-streaming-cold \
  --ssd-streaming-cache-experts "$CACHE" --role coordinator --layers 0:16 \
  --listen "$COORD" 9911 --host 127.0.0.1 --port 8080 \
  --tokens 256 --max-completion-tokens 1024

# GPU 1
DS4_LOCK_FILE="$PWD/gpu1.lock" CUDA_VISIBLE_DEVICES=1 ./ds4 \
  --cuda -m "$MODEL" --ctx 8192 --prefill-chunk 4 --ssd-streaming --ssd-streaming-cold \
  --ssd-streaming-cache-experts "$CACHE" --role worker --layers 17:26 \
  --coordinator "$COORD" 9911 --listen "$LOCAL" "$PORT"

# Each Mac, with LAYERS from its row above
DS4_Q4_METAL_ROWS=1 ./ds4 --metal -m "$MODEL" --ctx 8192 --prefill-chunk 4 \
  --ssd-streaming --ssd-streaming-cold --ssd-streaming-cache-experts "$CACHE" \
  --role worker --layers "$LAYERS" --coordinator "$COORD" 9911 --listen "$LOCAL" "$PORT"
```

Wait for the complete route before sending a request. Keep the working directory available for runtime assets. The generation ceiling applies inside the shared context budget. A smaller amount of remaining context can further reduce output length.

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

The repeated-prompt experiment used a private, empty disk snapshot directory on ext4. Add the following options to the coordinator for a dedicated run. Use a new directory for each trust boundary. Snapshots can contain sensitive prompt data.

```sh
--kv-disk-dir "$SNAPSHOTS" --kv-disk-space-mb 16384 --kv-cache-min-tokens 32 \
--kv-cache-cold-max-tokens 500000 --kv-cache-boundary-trim-tokens 2 \
--kv-cache-boundary-align-tokens 1 --kv-cache-continued-interval-tokens 0 \
--kv-cache-reject-different-quant
```

## Interpreting measurements

The README trial used a 500,000-token configuration, four-token chunks and 4 GiB of Rust host cache per CUDA process. Sampled VRAM changed from 9,142 to 9,140 MiB on GPU 0 and from 9,896 to 8,116 MiB on GPU 1. The samples were taken at different times and are unsuitable for peak-memory comparisons. The short prompts did not allocate a full context.

The separate replay used 192 requests per seed across 40 keys. It compared 28 fixed slots with 24–32 dynamic slots at 13.5 MiB each. A long-context job ran concurrently. Repeat the replay on idle devices before drawing performance conclusions. Report prefill and decode separately and check token IDs and EOS against a reference before comparing speed.
