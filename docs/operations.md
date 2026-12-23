# Operating the five-stage service

## Deployment boundary

Use one operator-managed cluster on a private network. Run the model and dashboard from versioned checkouts. Keep models, launch environment files, SSH configuration, logs and KV snapshots outside the repository. Build the native executables on the target platform. Keep each prepared directory and its Metal shaders together. Distributing prebuilt binaries would require separate runtime compatibility checks and a licensing decision for original Rhino code.

The [dashboard installer](../monitor/install.sh) installs a Python collector and prebuilt web files under a user prefix. It verifies a pinned payload. It does not install CUDA, run the engine or configure remote login. The [gateway](../gateway/README.md) is optional and needs separate dependencies. The engine works without either service.

## Network and roles

The reference launcher assumes the hosts can reach one another directly. Provide a stable private IPv4 address for each machine. The worker registration port is not the only connection. Each upstream stage must also reach the next stage's data listener. For isolated Thunderbolt links or WSL2 behind NAT, establish routes or private forwarding first. The original lab used a separate tunnel setup. The script does not configure routes, firewall rules or SSH.

| Process | Bind address | TCP port | Role |
|---|---|---:|---|
| GPU 0 | COORD | 9911 | Registration |
| GPU 1 | LOCAL | 9912 | Worker |
| Mac A | LOCAL | 9913 | Worker |
| Mac C | LOCAL | 9914 | Worker |
| Mac B | LOCAL | 9915 | Worker |
| Inference API | 127.0.0.1 on CUDA host | 8080 | Model discovery and chat |
| Optional NGINX | 127.0.0.1 on gateway host | 8181 | Session checks |
| Dashboard | 127.0.0.1 on Mac A | 8787 | Read-only telemetry |

Keep worker listeners on the private network. Use authenticated tunnels for off-host API access. A client with direct access to the inference port can bypass the optional gateway. The gateway can expire client sessions but it does not isolate model state or prefix data. Start with one trusted client at a time.

## Launch

Use the [build instructions](../README.md#build-and-test) on every host. Pin the same Rhino commit with `git checkout --detach COMMIT` in each clean clone before building. Compare the model digest across complete GGUF copies with `shasum -a 256` on macOS or `sha256sum` on Linux. For layer packs, verify the source digest and the range recorded when generating the pack.

In each shell set the following variables. Replace the example addresses and paths with local values. GPU 1 normally shares the coordinator's private host address. For each Mac, use that Mac's reachable address as LOCAL.

```sh
export MODEL=/path/to/flash.gguf
export COORD=10.0.0.10
export LOCAL=10.0.0.11
export CTX=8192
export CACHE=1GB
```

Run one command per process from its repository root. The final two optimizations are opt-in. Omit `RIHNO_TUNED=1` on GPU 0 and Mac B for the control. The variables below affect only the launched process.

```sh
RIHNO_TUNED=1 ./scripts/run-stage.sh gpu0
./scripts/run-stage.sh gpu1
./scripts/run-stage.sh mac-a
./scripts/run-stage.sh mac-c
RIHNO_TUNED=1 ./scripts/run-stage.sh mac-b
```

The script selects one role and runs in the foreground. Launchers use per-role lock files under `target/`. Keep one instance per device. Use `--dry-run` to inspect arguments without reading a model. The [measured settings](pipeline.md) increase memory budgets and enable disk snapshots. Start with the smoke-test defaults.

## Readiness and recovery

1. Start the coordinator first, then GPU 1, A, C and B. Wait for all four workers and the coordinator's complete route ending in `local output`. Check inclusive ranges against the [placement table](pipeline.md#example-placement).
2. Check `/v1/models` and run the short chat from the README. Require a successful response with the expected answer and a stop reason. The dashboard can show healthy device telemetry during a broken inference route.
3. Start the optional gateway after chat works. In a separate shell on Mac A start the monitor. Its default layout is a reference. The lab-only log mode can display an observed route.
4. For a managed deployment, supervise the foreground commands with systemd on Linux and launchd on macOS. Use a dedicated unprivileged account, absolute paths, a private environment file, bounded restart delays and a restart limit. Ensure WSL2 and the model volumes are running before starting workers. The scripts do not install or register startup jobs.
5. Watch GPU memory, Mac memory pressure, swap growth, disk free space, TTFT and decode speed. Treat a missing worker, stale route, repeated token failure or persistent swap growth as a reason to stop new work. Keep debug logs private and rotate them.

## Upgrade or roll back

Build a separate checkout before the maintenance window. Record the working commit, model digest and configuration. Drain requests and stop ingress, then stop workers in reverse order and the coordinator last. Use Ctrl+C for foreground processes or stop the matching supervised service. Start the complete new route with a fresh private snapshot directory. Run the readiness checks before opening ingress. On failure, stop the new route and restart all five previous binaries with their original environment. Keep the prior checkout until verification finishes. Reissue gateway sessions after a gateway restart.

For a dashboard rollback, run the installer from a previously verified commit with the same prefix. It switches the managed launcher to that version. Avoid replacing a running install in place. Restart the collector after switching.
