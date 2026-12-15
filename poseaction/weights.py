"""Download or verify the two published PoseAction baseline state dictionaries."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

BASE = "https://github.com/ArteryLee/PoseAction-Release/releases/download/v1.0.0/"
MODELS = {
    "r50": (
        "poseaction-r50-demo.pth",
        "803b9a194edf506bd8e21823ebe3e539a12152a6a3e98f0e51cb80efc6d73ae8",
    ),
    "r101": (
        "poseaction-r101.pth",
        "5155d02ba9a393fe10bded66c190db94750971696edc7b1359d723970cef7932",
    ),
}


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Check the file before using it.")


def fetch(name, folder, verify=False):
    filename, expected = MODELS[name]
    dest = folder / filename
    if verify or dest.exists():
        check(dest, expected)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {filename} ...", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / filename
            with urllib.request.urlopen(BASE + filename, timeout=60) as src, path.open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            check(path, expected)
            path.replace(dest)
    print(f"Verified: {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--dir", type=Path, default=Path("weights"))
    parser.add_argument("--verify", action="store_true", help="verify local files only")
    args = parser.parse_args()
    try:
        for name in args.models:
            fetch(name, args.dir, args.verify)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
