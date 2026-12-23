#!/usr/bin/env bash
# Foreground runner for one role on a private, directly routed network.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
usage() {
    echo 'Usage: MODEL=/path/model.gguf COORD=address [LOCAL=address] scripts/run-stage.sh gpu0|gpu1|mac-a|mac-c|mac-b [--dry-run]' >&2
    exit 2
}
[[ $# == 1 || ( $# == 2 && $2 == --dry-run ) ]] || usage
role=$1
case "$role" in
    gpu0) backend=cuda; layers=0:19;  port=9911 ;;
    gpu1) backend=cuda; layers=20:26; port=9912 ;;
    mac-a) backend=metal; layers=27:30; port=9913 ;;
    mac-c) backend=metal; layers=31:34; port=9914 ;;
    mac-b) backend=metal; layers=35:42; port=9915 ;;
    *) usage ;;
esac
: "${MODEL:?Set MODEL to the absolute path of the local Flash Q4 GGUF}"
: "${COORD:?Set COORD to the private address of GPU 0}"
[[ $MODEL == /* ]] || usage
ctx=${CTX:-8192}
cache=${CACHE:-1GB}
[[ $ctx =~ ^[1-9][0-9]*$ ]] || usage
dir="$root/target/ds4-$backend"
exe="$dir/ds4"
export DS4_LOCK_FILE="${DS4_LOCK_FILE:-$root/target/$role.lock}"
export DS4_Q4_CHUNK_RESERVE=1
if [[ $backend == cuda ]]; then
    export CUDA_VISIBLE_DEVICES=${role#gpu} DS4_CUDA_SSD_SORT_SELECTED_READS=1
    export DS4_CUDA_NO_Q8_F16_CACHE=1 DS4_CUDA_NO_Q8_F32_CACHE=1
    export DS4_HOST_EXPERT_MIB=${DS4_HOST_EXPERT_MIB:-1024} DS4_WSL_STRIPES=4 RIHNO_EXPERT_HEAT=1
    chunk=4
else
    export DS4_Q4_METAL_ROWS=1 RIHNO_METAL_WIDE=1 DS4_METAL_Q4_SELECTED_OVERLAP_SHARED=1
    export DS4_METAL_DENSE_SOURCE="$dir/dense-cuda-q8.metal"
    chunk=2
fi
args=("--$backend" -m "$MODEL" --ctx "$ctx" --layers "$layers" --prefill-chunk "$chunk"
      --ssd-streaming --ssd-streaming-cold --ssd-streaming-cache-experts "$cache")
if [[ $role == gpu0 ]]; then
    exe="$dir/ds4-server"
    export RIHNO_MIXED_ROWS=1 RIHNO_PP=1 RIHNO_HASH_READ=1
    args+=(--role coordinator --listen "$COORD" 9911 --host 127.0.0.1 --port 8080
           --tokens 256 --max-completion-tokens 1024)
    if [[ ${RIHNO_TUNED:-0} == 1 ]]; then
        export RIHNO_OVERLAP=1 DS4_ASYNC_UPLOAD=1
    fi
else
    : "${LOCAL:?Set LOCAL to a reachable private address on this worker}"
    args+=(--role worker --nothink --coordinator "$COORD" 9911 --listen "$LOCAL" "$port")
    if [[ $role == mac-b && ${RIHNO_TUNED:-0} == 1 ]]; then
        export RIHNO_METAL_BATCH=1 DS4_METAL_MOE_SOURCE="$dir/moe-pair.metal"
    fi
fi
if [[ ${2:-} == --dry-run ]]; then
    printf '%q ' "$exe" "${args[@]}"
    printf '\n'
    exit 0
fi
[[ -x $exe && -s $MODEL && -r $MODEL ]] || { echo "Check binary and GGUF for $role" >&2; exit 1; }
if [[ $backend == metal ]]; then
    [[ -s $DS4_METAL_DENSE_SOURCE ]] || { echo "Missing dense Metal shader" >&2; exit 1; }
    if [[ -n ${DS4_METAL_MOE_SOURCE:-} && ! -s $DS4_METAL_MOE_SOURCE ]]; then
        echo "Missing MoE shader" >&2; exit 1
    fi
fi
cd "$dir"
exec "$exe" "${args[@]}"
