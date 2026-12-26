#!/bin/bash
# Run on Mac mini A. Moves all three Macs from Cascade to Qwen4, or back. check changes nothing.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  qwen4|cascade|check) ;;
  *) echo 'Usage: qwen4/switch.sh qwen4 | cascade | check' >&2; exit 2 ;;
esac

# The running Cascade relay names its ssh.conf. Keep it for the way back.
conf=$(ps -axo command | sed -n 's/^[^ ]*ssh -F \(.*\) -NT .*/\1/p' | head -1)
[[ -z $conf ]] || echo "$conf" > home/cascade-ssh-conf
[[ -f home/cascade-ssh-conf ]] || { echo 'Start Cascade once with cluster.py, so that its ssh.conf can be found.' >&2; exit 1; }
conf=$(<home/cascade-ssh-conf)
[[ -f home/cluster-name ]] || echo "qwen4-$(openssl rand -hex 4)" > home/cluster-name
name=$(<home/cluster-name)

on() { if [[ $1 == A ]]; then bash -c "$2"; else ssh -n -F "$conf" "$1" "$2"; fi; }
if [[ $1 == check ]]; then
    # A shell that reaches a Mac which EXO on the same Mac does not reach means EXO lost Local Network access.
    curl --noproxy '*' -fs -m 10 http://127.0.0.1:52425/state > home/state.json || { echo 'EXO on Mac A does not answer.' >&2; exit 1; }
    ips=$(python3 - home/state.json <<'PY'
import json, sys
state = json.load(open(sys.argv[1]))
print("EXO sees", sum(map(len, state["topology"]["connections"].values())), "of 6 links", file=sys.stderr)
print(*(i["ipAddress"] for n in state["nodeNetwork"].values() for i in n["interfaces"]
        if i["ipAddress"].startswith(("169.254.", "172.", "192.168.", "10."))))
PY
    )
    for mac in A B C; do
        echo "== shell on Mac $mac"
        on "$mac" "for ip in $ips; do curl --noproxy '*' -s -m 4 -o /dev/null -w \"\$ip %{http_code}\\n\" http://\$ip:52425/node_id; done
            grep -hE 'could not send|can send again|ran out|Insufficient|connect' ~/exo-custom-agent/qwen4/exo.log | tail -4 | cut -c1-200" || true
    done
    exit
fi

# Same scripts and patch everywhere, before anything is stopped.
if [[ $1 == qwen4 ]]; then
    for mac in B C; do on "$mac" 'git -C ~/exo-custom-agent pull -q'; done
    echo 'Checking the model files. The first time this downloads 35 GB; what runs now keeps running.'
    ./exo.sh fetch
    for mac in B C; do
        echo "Mac $mac: copying what is missing from Mac A"
        rsync -a --partial -e "ssh -F $conf" home/models/*oQ4e-mtp "$mac:exo-custom-agent/qwen4/home/models/"
    done
fi
# Whichever EXO holds the API port, Cascade's or this one. Wait for the process and not only
# for the port: it closes the port seconds before it ends, and a start in between is refused.
stop='pids=$(lsof -nP -tiTCP:52425 -sTCP:LISTEN) || exit 0
echo "$pids" | xargs kill -INT
for i in $(seq 90); do echo "$pids" | xargs kill -0 2>/dev/null || exit 0; sleep 1; done
exit 1'
for mac in A B C; do
    on "$mac" "$stop" || { echo "EXO on Mac $mac did not stop. Nothing was started." >&2; exit 1; }
    echo "Mac $mac: EXO stopped"
done

if [[ $1 == cascade ]]; then
    exec python3 "$(dirname "$conf")/cluster.py" --start
fi
for mac in A B C; do
    # In a Terminal window on that Mac: macOS can deny Local Network access to what ssh starts,
    # and take it away again when the session that started it ends.
    on "$mac" "echo '~/exo-custom-agent/qwen4/exo.sh start $name' > ~/qwen4.command
        chmod +x ~/qwen4.command
        open ~/qwen4.command"
    echo "Mac $mac: starting in a Terminal window"
done
echo 'Keep those windows open. If a Mac asks for Local Network access, choose Allow.'
curl --noproxy '*' -fs --retry 90 --retry-delay 1 --retry-connrefused -o /dev/null http://127.0.0.1:52425/v1/models ||
    { echo 'EXO did not start on Mac A. Check its Terminal window.' >&2; exit 1; }
exec ./exo.sh load
