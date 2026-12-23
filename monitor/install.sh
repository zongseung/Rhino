#!/bin/sh
# User-local installation of the read-only Rhino monitor.
set -eu
revision=f9598958c1450c080a4158aa9e92e5e6d476f79a
prefix=${PREFIX:-"$HOME/.local"}
command -v python3 >/dev/null || { echo "Python 3.9+ required" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 --max-time 90 \
  "https://codeload.github.com/zongseung/Rhino/tar.gz/$revision" -o "$work/source.tgz"
python3 - "$work/source.tgz" "$prefix" "$revision" <<'INSTALL'
import hashlib
import os
from pathlib import Path
import shlex
import sys
import tarfile
import tempfile

if sys.version_info < (3, 9):
    raise SystemExit("Python 3.9+ required")
archive, prefix, revision = sys.argv[1:]
base = Path(prefix).resolve()
target = base / "share" / "rhino-monitor" / revision
link = base / "bin" / "rhino-monitor"
marker = "# Managed by Rhino monitor"
if link.is_symlink() or (link.exists() and not link.read_bytes().startswith(("#!/bin/sh\n"+marker+"\n").encode())):
    raise SystemExit(f"Refusing to replace unrelated command {link}")
files = {
    "serve.py": "ae6b85202e93faccc38344d5f171fcdf36994d7ba6c8cb0dafa0dc72049a0b89",
    "web/app.js": "e82dcf26dc4304b5216d151cbf6dba5c93d76ad5f6232833fc1dbdde3759f5a1",
    "web/index.html": "8387fc5de16b2f18b10bf72e84e10b1fefa16969a53453650194fc184a40b9dc",
    "web/font.css": "ade148bbea3d00d8c15bdd8b944208b93e415c7b360ea2ec4e32ced67510ce83",
    "web/OFL.txt": "c27a3c53c3beed7f5c26853afa15991478ff7145d3754a36b0382f84e10c0d03",
    "web/style.css": "acceb1cfc655fba2385ed0291c136f32c977963d27e181f1ceda871afb0c1b05",
    "taste-LICENSE": "4575a543ab88dad12ccea7d97e563d0bce5b448b06072e65d3264497dad326df",
}
payload = {}
with tarfile.open(archive, "r:gz") as src:
    for name, digest in files.items():
        entry = src.getmember(f"Rhino-{revision}/monitor/{name}")
        if not entry.isfile() or entry.size > 1024*1024:
            raise SystemExit(f"Invalid file {name}")
        data = src.extractfile(entry).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch for {name}")
        payload[name] = data
target.parent.mkdir(parents=True, exist_ok=True)
link.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
    build = Path(tmp) / "build"
    (build / "web").mkdir(parents=True)
    for name, data in payload.items():
        (build / name).write_bytes(data)
    if target.exists():
        if any((target / name).read_bytes() != data for name, data in payload.items()):
            raise SystemExit(f"Modified install found at {target}")
    else:
        build.rename(target)
with tempfile.NamedTemporaryFile(mode="w", dir=link.parent, delete=False) as launcher:
    script = shlex.quote(str(target / "serve.py"))
    launcher.write(f'#!/bin/sh\n{marker}\nexec python3 {script} "$@"\n')
os.chmod(launcher.name, 0o755)
os.replace(launcher.name, link)
print(f"Installed {link}\nRun {shlex.quote(str(link))} --live")
INSTALL
