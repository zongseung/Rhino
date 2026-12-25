from pathlib import Path
import ipaddress
import json
import os
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request

root = Path(__file__).resolve().parent
os.chdir(root)
role = sys.argv[1]
bundle = Path('/Applications/EXO.app/Contents/Resources/exo')
home = root / 'native-home'
native = root / 'native'
binary = native / 'py/bin/python3.13'
pid_file = root / 'native.pid'
awake_file = root / 'native-awake.pid'
api = 'http://127.0.0.1:52425/state'


def command(pid):
    return sp.run(['ps', '-p', str(pid), '-o', 'args='],
                  capture_output=True, text=True).stdout.strip()


def managed_pid():
    pid = int(pid_file.read_text())
    args = command(pid)
    if not (args.startswith(str(binary) + ' -m exo ') and
            '--api-port 52425' in args):
        raise RuntimeError('The active API does not belong to the managed Cascade service.')
    return pid


def keep_awake(pid):
    if awake_file.exists():
        old = int(awake_file.read_text())
        if command(old) == f'/usr/bin/caffeinate -is -w {pid}':
            return
    # Prevent idle/system sleep while this EXO service is alive.
    with open(root / 'native.log', 'ab') as log:
        process = sp.Popen(['/usr/bin/caffeinate', '-is', '-w', str(pid)],
                           stdin=sp.DEVNULL, stdout=log, stderr=log,
                           start_new_session=True)
    awake_file.write_text(str(process.pid))


def service_state():
    with urllib.request.urlopen(api, timeout=5) as response:
        return json.load(response)


def idle_island(state):
    return (len(state.get('nodeMemory', {})) <= 1 and
            not state.get('instances') and
            not any('TextGeneration' in v and
                    v['TextGeneration']['taskStatus'] in ('Running', 'Pending')
                    for v in state.get('tasks', {}).values()))


def stop_idle_service(pid):
    os.kill(pid, signal.SIGINT)
    for _ in range(32):
        if not command(pid) or command(pid).endswith('<defunct>'):
            break
        time.sleep(.5)
    else:
        raise RuntimeError('The idle service did not stop; refusing to start a second service.')


with socket.socket() as s:
    already_listening = s.connect_ex(('127.0.0.1', 52425)) == 0

if already_listening:
    existing = managed_pid()
    state = service_state()
    if idle_island(state) and (role in ('B', 'C') or '--restart-idle' in sys.argv):
        print('Rejoining an isolated idle EXO service:', existing, flush=True)
        stop_idle_service(existing)
    else:
        keep_awake(existing)
        print('port 52425 already active; sleep prevention enabled')
        sys.exit(0)

(home / 'models').mkdir(exist_ok=True, parents=True)
cards = home / 'custom_model_cards'
cards.mkdir(exist_ok=True, parents=True)
source = (root / 'data/custom_model_cards' /
          'mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit.toml')
contents = source.read_text()
assert 'context_length = 1048576' in contents
(cards / source.name).write_text(contents)
env = dict(os.environ, EXO_DASHBOARD_DIR=str(bundle / '_internal/dashboard'),
           PYTHONPATH=':'.join(str(native / x) for x in ('exo-1.0.71/src', 'lm', 'early', 'base')),
           PYTHONDONTWRITEBYTECODE='1', EXO_HOME=str(home),
           EXO_MODELS_READ_ONLY_DIRS=str(Path.home() / '.exo/models'), EXO_OFFLINE='true',
           EXO_LIBP2P_NAMESPACE=(root / 'namespace').read_text().strip(),
           HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
args = [str(binary), '-m', 'exo', '--no-fast-synch', '--offline',
        '--api-port', '52425', '--libp2p-port', '52426', '--no-batch']
if role == 'A':
    args += ['--force-master']
if role in ('B', 'C'):
    addr = str(ipaddress.IPv4Address(sys.argv[3]))
    args += ['--bootstrap-peers', f'/ip4/{addr}/tcp/52426/p2p/{sys.argv[2]}']
with open('native.log', 'ab') as log:
    p = sp.Popen(args, stdin=sp.DEVNULL, stdout=log, stderr=log, env=env,
                 start_new_session=True)
pid_file.write_text(str(p.pid))
time.sleep(2)
if p.poll() is not None:
    raise RuntimeError(f'EXO stopped with exit code {p.returncode}')
keep_awake(p.pid)
print(p.pid, p.poll())
