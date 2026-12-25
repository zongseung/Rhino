"""Stage the verified overlay in a fresh tree. Never change the source or an active installation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def prepare(source: Path, target: Path) -> None:
    manifest = json.loads((ROOT / "upstream.json").read_text())
    if source == target or source in target.parents or target.exists():
        raise SystemExit("Choose a new destination outside the upstream checkout")
    for name, expected in manifest["files"].items():
        path = source / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != expected:
            raise SystemExit(f"Wrong base for {name}. Use clean EXO {manifest['tag']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nemotron-", dir=target.parent) as tmp:
        stage = Path(tmp) / "stage"
        for folder in ("src", "resources"):
            shutil.copytree(source / folder, stage / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"))
        for name in manifest["files"]:
            shutil.copyfile(ROOT / "overlay" / name, stage / name)
        shutil.copytree(ROOT / "context-mode", stage / "src/exo/api/context_mode")
        stage.rename(target)
    print(f"Prepared {len(manifest['files'])} overlay files in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "native/exo-1.0.71")
    args = parser.parse_args()
    prepare(args.upstream.resolve(), args.output.resolve())
