# Strata compatibility and cache experiment

## Model gate

Build the read-only probe against a separate [Strata checkout](https://github.com/Niko1221/Strata) with its engine headers. The probe only needs the complete GGUF header and tensor directory. Copy a bounded prefix first. The probe rejects inputs larger than 16 MiB to keep the original reader from mapping the whole model.

```sh
mkdir -p target
c++ -std=c++17 -I"$STRATA/engine/include" scripts/check-strata.cpp -o target/check-strata
dd if="$MODEL" of=target/header.local bs=1048576 count=16
target/check-strata target/header.local
```

With the lab Flash Q4 file, the first 16 MiB were sufficient. The reader reported deepseek4, 43 blocks, 256 Experts, top 6 and 129 Q4_K Expert tensors. The Strata architecture check returned exit code 1. Exit code 2 denotes a parse or input failure. A passing check alone would not establish inference compatibility.

## DeepSeek V4 Flash Q4 FFN on CPU

The [test script](../scripts/test-strata.sh) applies the [reader patch](../patches/strata-deepseek4.patch) in a temporary include directory. The upstream checkout and serving binaries stay unchanged. Use the tested Strata revision `53f58154dc32c889d34be7ccd2a0985fc4fa97c7` and DwarfStar revision `2c2efbae63e174619c8a5122666f075d78992153` on macOS or Linux.

```sh
# A complete Flash Q4 file
scripts/test-strata.sh "$STRATA" "$DS4" "$MODEL" $(seq 0 42)
# A sparse local copy containing layers 27 through 30
scripts/test-strata.sh "$STRATA" "$DS4" "$LOCAL_MODEL" 27 28 29 30
```

The dedicated `DeepSeek4FFNTarget` checks the architecture, per-layer compression schedule and 1,328 tensor descriptors including the I32 token tables and 129 Q4_K expert tensors. The directory mapping is capped at 16 MiB. The [CPU backend](../strata/ffn.hpp) reads one matrix at a time with positional reads. Shape and file size checks cannot detect holes in a sparse shard, so use only the assigned layers. The test rejects all-zero slices, truncated payloads, invalid expert counts and oversized directories.

The input is a deterministic 4,096-element vector at the FFN boundary after normalization, with token ID 42 for the first three hash-routed layers. Later layers use biased top-six selection with unbiased weights. The comparison covers selected IDs, weights, the six routed Q4_K experts, the shared Q8_0 expert and their sum. The reference uses DwarfStar CPU dot products, top-k, softplus and SwiGLU with the same tensor lookup and FFN orchestration. IDs must match exactly. The relative L2 error threshold is 1e-4 for each vector.

On the lab file, the WSL CPU test matched on 43 independent blocks. Mac A passed on layers 27–30 with a maximum FFN relative L2 error of 9.96e-7. These results cover a single test vector per layer. They do not test attention, hyper-connections, KV state, GPU execution, token generation or throughput. The full-graph guard still rejects DeepSeek in the Qwen engine. The [prior port](https://github.com/Niko1221/Strata/pull/3589) used a different expert format.

## Cache experiment

The CUDA integration uses Strata's [ExpertHeat header](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/engine/include/strata/hy4flash_gguf/expert_heat.hpp) unchanged under its [MIT notice](../third_party/strata/LICENSE). It is a host-side C++ policy. Existing Rust I/O and device code retain responsibility for transfers.

Prepare a fresh CUDA build with the repository instructions. Set `RIHNO_EXPERT_HEAT=1` only on a test worker. The default is protected LRU. The experimental path applies to six selected Flash Q4 Experts. It counts layer wraps as decode steps, suppresses duplicate consecutive lookups and samples up to 32 candidates. Six slots within the existing budget handle rejected admissions. Prefetch reservations, current hits and pending writes stay protected. Multi-token prefill uses the original policy.

```sh
mkdir -p target
c++ -std=c++17 -O2 -Ithird_party/strata cuda/heat-test.cpp -o target/heat-test
target/heat-test
```

Host-only simulation with four seeds, 407 slots and ten layers. Each trace has 96,000 lookups. Reuse samples 80% from a pool of 32 per layer. Shift moves this pool halfway through. Uniform uses all 256.

| Trace | LRU misses | Heat misses |
| --- | ---: | ---: |
| Uniform | 81,327 | 81,064 |
| Reuse | 28,859 | 18,578 |
| Shift | 29,625 | 30,524 |

These are simulated routing decisions. No generation speedup or model equivalence has been measured. Before enabling by default, compare real prompts with identical cache budgets, token IDs, EOS, bytes copied and decode timing. Include prompt changes to expose stale popularity.

The [short distributed execution check](strata-stages.md) covers the hybrid CUDA and Metal workers and the CPU attention bridge.
