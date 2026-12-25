#!/bin/bash
# Run on Mac mini A. Moves all three Macs from Cascade to Qwen4, or back.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  qwen4|cascade) ;;
  *) echo 'Usage: qwen4/switch.sh qwen4 | cascade' >&2; exit 2 ;;
esac

# The running Cascade relay names its ssh.conf. Keep it for the way back.
conf=$(ps -axo command | sed -n 's/^[^ ]*ssh -F \(.*\) -NT .*/\1/p' | head -1)
[[ -z $conf ]] || echo "$conf" > home/cascade-ssh-conf
[[ -f home/cascade-ssh-conf ]] || { echo 'Start Cascade once with cluster.py, so that its ssh.conf can be found.' >&2; exit 1; }
conf=$(<home/cascade-ssh-conf)
[[ -f home/cluster-name ]] || echo "qwen4-$(openssl rand -hex 4)" > home/cluster-name
name=$(<home/cluster-name)

on() { if [[ $1 == A ]]; then bash -c "$2"; else ssh -n -F "$conf" "$1" "$2"; fi; }
# Same scripts and patch everywhere, before anything is stopped.
[[ $1 == cascade ]] || for mac in B C; do on "$mac" 'git -C ~/exo-custom-agent pull -q'; done
# Whichever EXO holds the API port, Cascade's or this one.
stop='port() { lsof -nP -tiTCP:52425 -sTCP:LISTEN; }
port | xargs kill -INT
for i in $(seq 90); do port >/dev/null || exit 0; sleep 1; done
exit 1'
for mac in A B C; do
    on "$mac" "$stop" || { echo "EXO on Mac $mac did not stop. Nothing was started." >&2; exit 1; }
    echo "Mac $mac: EXO stopped"
done

if [[ $1 == cascade ]]; then
    exec python3 "$(dirname "$conf")/cluster.py" --start
fi
for mac in B C; do
    # In a Terminal window there: macOS can deny Local Network access to what ssh starts.
    on "$mac" "echo '~/exo-custom-agent/qwen4/exo.sh start $name' > ~/qwen4.command
        chmod +x ~/qwen4.command
        open ~/qwen4.command"
    echo "Mac $mac: starting in a Terminal window"
done
./exo.sh start "$name"
echo 'If a Mac asks for Local Network access, choose Allow.'
exec ./exo.sh load
