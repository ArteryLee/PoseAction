"""Prepare a local, pinned AlphAction source tree without its old CUDA build."""

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

REV = "4ea202d7491e184f2cae3984aadd8adab62a368d"
VENDOR = Path(__file__).resolve().parents[1] / ".vendor"


def prepare(source):
    source = Path(source).resolve()
    with tempfile.TemporaryDirectory(dir=VENDOR.parent) as tmp:
        root = Path(tmp)
        archive = root / "source.zip"
        subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={source.as_posix()}",
                "-C",
                str(source),
                "archive",
                "--format=zip",
                "-o",
                str(archive),
                REV,
                "alphaction",
                "config_files",
            ],
            check=True,
        )
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith((".py", ".yaml")):
                    z.extract(name, root)
        pkg = root / "alphaction"
        (pkg / "dataset/__init__.py").write_text("")  # no legacy AVA dataset imports
        (pkg / "layers/__init__.py").write_text(
            "from .batch_norm import FrozenBatchNorm3d\n"
            "from poseaction.ops import ROIAlign3d, ROIPool3d, SoftmaxFocalLoss, SigmoidFocalLoss\n"
        )
        feature = pkg / "modeling/roi_heads/action_head/roi_action_feature_extractor.py"
        # Memory and current proposals already reside on the same device.
        text = (
            feature.read_text().replace('device="cuda"', "device=device").replace('.to("cuda")', "")
        )
        feature.write_text(text)
        ia = feature.with_name("IA_structure.py")
        # Old upstream passed a bool positionally as the Conv3d stride.
        ia.write_text(ia.read_text().replace(", 1, bias)", ", 1, bias=bias)"))
        VENDOR.mkdir(exist_ok=True)
        for folder in ("config_files", "alphaction"):
            shutil.copytree(root / folder, VENDOR / folder, dirs_exist_ok=True)
        (VENDOR / "revision").write_text(REV)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="path to a Git clone of MVIG-SJTU/AlphAction")
    prepare(parser.parse_args().source)
