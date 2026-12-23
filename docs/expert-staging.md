# Flash Q4 routed expert experiments

Both options are off by default. They preserve the layer split and sampling policy and operate on the six experts selected for the **current** token. They do not depend on speculative decoding.

Prepare CUDA and Metal from clean pinned ds4 trees as described in the README. Link CUDA against the matching Rust release library. Deploy the Metal shader alongside the selected worker and keep the ordinary dense shader override if using it in the baseline.

## GPU 0

Set these variables only on the CUDA coordinator. Keep the usual SSD streaming, file-backed model and host cache settings. Do not set DS4_CUDA_DISABLE_SSD_SORT_SELECTED_READS.

```sh
export DS4_CUDA_SSD_SORT_SELECTED_READS=1
export DS4_ASYNC_UPLOAD=1
export RIHNO_OVERLAP=1
```

The [window](../cuda/staging.hpp) is for the lab partition ending at layer 19. It skips the hash reader's active work, unsupported shapes, oversized transfers and batches without an existing event-protected upload stream. The normal loader handles those cases. The [Rust I/O lanes](../io/src/staging.rs) accept up to three exact file ranges ahead of consumption, using four existing pinned buffers. Each ticket owns a descriptor until joined. A lane that is busy or fails a read falls back to demand I/O. The caller drains outstanding work on exit.

Before scheduling a new write, the owner waits for the previous DMA using the same slot. It joins each read before looking up the range in the host cache. A miss leaves the destination untouched and updates admission statistics. The cache can copy from the immutable pinned payload while CUDA uploads it. Only the owner publishes GPU cache entries, after the existing upload fence. Check the coordinator log for both `CUDA event upload active` and `rihno: pinned SSD range completions=`. The latter counts completed ranges, not bytes or tokens.

## Mac B

Set the following in the worker launcher. Use an absolute path to the shader from the prepared Metal tree. Copy that file to the remote machine first.

```sh
export DS4_METAL_MOE_SOURCE="$PWD/moe-pair.metal"
test -s "$DS4_METAL_MOE_SOURCE" || exit 1
export RIHNO_METAL_BATCH=1
```

The shader override selects the [paired projection kernel](../patches/expert-pair.patch). The environment flag enables a one-time dispatch diagnostic. Verify that the log shows `experts=6 path=q4_slots6_pair_swiglu`. The six-slot dispatch already exists upstream. The patch shares activation loads and their partial sums between gate and up, keeps the per-projection accumulation order and feeds the reduced values directly to SwiGLU. Each position is still decoded separately.

## Comparison

Keep the same model, ordered greedy prompts, worker split and prefill settings. Enable `DS4_DIST_DECODE_PROFILE=1` on the coordinator. Run `python3 scripts/decode-profile.py coordinator.log` on a completed five-stage run. Compare emitted text, token counts and finish reasons, and run functional checks independently. Restore the baseline by restarting without these experimental variables or the paired shader override.

The host-side checks exercise lane ownership, offsets, incomplete reads, event failures and draining a partially scheduled window. The C++ test stubs CUDA events. Use the on-device diagnostic lines above to verify hardware execution separately.

```sh
cargo test --workspace --offline
c++ -std=c++17 -Wall -Wextra -Werror cuda/staging_test.cpp -o target/test-stage
target/test-stage
```

## Five-device result

On the same four greedy coding tasks as the [verification experiment](verification.md), with speculative generation off, the earlier baseline decoded 432 tokens in 191.594 s (2.255 tokens/s). Enabling both changes took 180.807 s (2.389 tokens/s). GPU 0 mean time including the output head fell from 186.17 to 159.22 ms. Mac B stayed close to 115 ms. The combined test does not establish a speedup from the Metal change alone. All four response strings, lengths and stop reasons matched. This was one run per configuration with prompts of 50–176 tokens.
