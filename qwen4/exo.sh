#!/bin/bash
# Qwen4 on the three Mac minis, in its own EXO next to the Cascade one. Everything it installs
# stays below qwen4/, except the uv and Rust download caches in ~/.cache and ~/Library/Caches.
set -euo pipefail
cd "$(dirname "$0")"
commit=a60b95698ca81737d367443674dd5563cbc9559b
model=mlx-community/Qwen4-35B-A3B-oQ4e-mtp
api=http://127.0.0.1:52425
usage() { echo 'Usage: qwen4/exo.sh setup | fetch | start NAME (same on all three Macs) | load (on A) | stop' >&2; exit 2; }
# From clean source, so that a changed exo.patch also takes effect.
patch_source() { git -C src checkout -q -f; git -C src clean -fdq -- resources src; git -C src apply ../exo.patch; }
running() { [[ -f exo.pid ]] && [[ $(ps -p "$(<exo.pid)" -o command=) == *"$PWD/venv/bin/exo "* ]]; }

case "${1:-}" in
  setup)
    running && { echo 'Stop it first: qwen4/exo.sh stop' >&2; exit 1; }
    uv=$(command -v uv || echo "$PWD/.uv/uv")
    [[ -x $uv ]] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.uv" UV_NO_MODIFY_PATH=1 sh
    rm -rf src
    git init -q src
    git -C src fetch -q --depth 1 https://github.com/exo-explore/exo.git "$commit"
    git -C src checkout -q FETCH_HEAD
    patch_source
    "$uv" venv -q --clear --python 3.13 venv
    "$uv" pip install -p venv -r requirements.txt
    # Fewer Rust jobs than cores: Cascade may still hold most of the 16 GB.
    CARGO_BUILD_JOBS=4 "$uv" pip install -p venv --no-deps ./src/rust/exo_rs -e ./src
    mkdir -p home dashboard
    echo 'No dashboard here. Use the API.' > dashboard/index.html
    touch home/.dashboard_opened
    echo "Ready. Next: qwen4/exo.sh fetch"
    ;;
  fetch)
    # EXO accepts a complete folder, so the 35 GB can arrive while another model still runs.
    dir="home/models/${model/\//--}"
    ./venv/bin/hf download "$model" --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 --local-dir "$dir" \
        --exclude '*.py' --exclude tokenizer_config.json
    # That repository has only a tokenizer that runs its own Python code. This is the same
    # vocabulary as plain data.
    ./venv/bin/hf download mlx-community/Qwen4-35B-A3B-4bit tokenizer.json tokenizer_config.json chat_template.jinja \
        --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 --local-dir "$dir"
    # Keeps Chinese and stray English words out of Korean answers. exo.patch applies it.
    ./venv/bin/hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA peft/adapter_model.safetensors \
        --revision 7aa8b663942e660f6b672b4584799778d4dac50c --local-dir "$dir/multilingual-fix"
    echo 'The model files are here.'
    ;;
  start)
    [[ ${2:-} =~ ^[A-Za-z0-9-]{6,}$ ]] || { echo 'NAME: at least 6 letters, digits or dashes, the same on all three Macs.' >&2; exit 2; }
    running && { echo 'Already running.'; exit; }
    if curl --noproxy '*' -s --max-time 2 -o /dev/null "$api/"; then
        echo 'Port 52425 is in use, probably by Cascade. Stop that EXO first.' >&2
        exit 1
    fi
    patch_source
    EXO_HOME=$PWD/home EXO_DASHBOARD_DIR=$PWD/dashboard EXO_ZENOH_NAMESPACE=$2 TOKENIZERS_PARALLELISM=false \
        nohup caffeinate -is "$PWD/venv/bin/exo" --api-port 52425 >>exo.log 2>&1 </dev/null &
    for _ in {1..60}; do
        if curl --noproxy '*' -fs --max-time 2 -o /dev/null "$api/v1/models"; then
            pgrep -f "^$PWD/venv/bin/python.* $PWD/venv/bin/exo " | head -1 > exo.pid
            echo 'EXO is running. When all three Macs run it: qwen4/exo.sh load on A'
            exit
        fi
        sleep 1
    done
    echo 'EXO did not start. Check qwen4/exo.log.' >&2
    exit 1
    ;;
  load) exec ./venv/bin/python load.py "$api" "${2:-$model}" "${3:-3}" ;;
  stop)
    running || { echo 'Not running.'; exit; }
    kill -INT "$(<exo.pid)"
    for _ in {1..60}; do running || { rm -f exo.pid; echo Stopped; exit; }; sleep .5; done
    echo 'EXO did not stop.' >&2
    exit 1
    ;;
  *) usage ;;
esac
