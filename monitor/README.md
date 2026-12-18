# Rihno monitor

A Korean-language dashboard for the five-device Flash Q4 profile. Run it on Mac A. The interface and metrics API share a read-only loopback server. The monitor does not require Redis, model files, an API key or a running generation job.

## Install with curl

Requires Python 3.9 or newer and curl. The installer fetches a pinned revision, checks the files and installs a user-local command. It needs no administrator privileges, npm or background service.

```sh
curl -fsSL https://raw.githubusercontent.com/zongseung/Rihno/main/monitor/install.sh -o rihno-install.sh
sh rihno-install.sh
"$HOME/.local/bin/rihno-monitor" --live
```

Open [the dashboard](http://127.0.0.1:8787). Stop the foreground process with Ctrl+C. Set `PREFIX` before installing to change the destination from `$HOME/.local`. A launcher and a versioned directory under `$PREFIX/share/rihno-monitor` are the only installed files.

## Live inputs

Use existing, trusted SSH host aliases in your OpenSSH config. Authenticate to the intended hosts and verify their host keys before starting. Pass `--ssh-config FILE` for a separate config. The collector uses strict host checks and non-interactive authentication.

| Source | Role | Required command |
| --- | --- | --- |
| Local machine | Mac A, layers 27–30 | macOS sysctl and vm_stat |
| rihno-cuda | WSL2, GPU 0 and GPU 1, layers 0–16 and 17–26 | nvidia-smi |
| rihno-c | Mac C, layers 31–34 | macOS sysctl and vm_stat |
| rihno-b | Mac B, layers 35–42 and output | macOS sysctl and vm_stat |

The model, hardware labels and route are fixed to this experiment. Device status indicates recent telemetry. The moving squares illustrate stage order. Neither proves that a particular inference request reached a stage.

- `--gpu-log PATH` reads prefill progress from the coordinator log on the CUDA host. The UI reports the average prefill rate separately from generation speed.
- `--local-log PATH` and `--worker-log PATH` switch the Mac probes to the lab guard format. Worker paths are relative to the remote home directory or absolute. Both remote Macs need the same path. Guard logs provide worker RSS and assume 16 GiB per Mac.
- `--samples FILE` reads a local one-minute log. Use it alone for file-only monitoring or with live probes to populate history. Each block starts with a UTC timestamp like `2026-01-01T00:00:00Z`. [Parser tests](test_serve.py) show the accepted lines. Three-field GPU records lack total capacity and assume 16 GiB.
- `--port N` selects a different local port. For a remote browser, use a trusted SSH tunnel to the monitoring host.

The server polls every five seconds while a client is active and idles after 30 seconds without reads. Refreshing a sleeping monitor can take two polling cycles. The API at `/api/metrics` returns numeric samples and up to an hour of history. It omits SSH targets, paths, raw log lines, prompts and credentials. Other local processes can read this endpoint.

CUDA usage covers the whole device. Mac usage estimates physical memory less free and file-backed pages. This estimate includes other processes and can differ from Activity Monitor. Check pressure and swap in each Mac's details. Sparklines use a local scale per device. The segmented percentage bars share a 0–100% scale. A gap indicates missing samples. Select a device or a row to inspect it. Press Escape to return.

## Development

From the repository root, use TypeScript 5.9.3 to rebuild the checked-in browser module. The frontend needs no external runtime dependencies.

```sh
tsc -p monitor
python3 -B monitor/test_serve.py
python3 monitor/serve.py --live
```

Layout developed with [Taste Skill](https://github.com/Leonxlnx/taste-skill) ([MIT](taste-LICENSE)) and custom pixel art. The embedded Instrument Sans font is distributed under the [SIL Open Font License](web/OFL.txt).
