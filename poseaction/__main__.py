"""PoseAction commands. Run from the root of a checkout."""

import argparse
import math
import random
from pathlib import Path

from . import LABELS, PROFILES
from .metrics import annotations, evaluate, report


def positive(n):
    if int(n) < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return int(n)


def parser():
    cli = argparse.ArgumentParser(prog="python -m poseaction")
    sub = cli.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("video", help="annotate a file, camera or video stream")
    run.add_argument("source", help="file, stream URL or camera:0")
    run.add_argument("output", nargs="?", type=Path, help="new .mp4; omit for live preview only")
    run.add_argument("--stream", action="store_true")
    run.add_argument(
        "--live", action="store_true", help="render immediately with latest available labels"
    )
    run.add_argument("--centered", action="store_true", help="64-frame demo context with lookahead")
    run.add_argument("--rolling", action="store_true", help="live baseline: last 64 frames")
    run.add_argument("--paper-demo", action="store_true", help="Figure 18 timing for NTU baselines")
    run.add_argument("--pose-json", type=Path, help="saved frame-indexed OpenPose pixel boxes")
    run.add_argument("--legacy-slots", action="store_true", help="replay the original box order")
    run.add_argument("--preview", action="store_true", help="show output with desktop OpenCV")
    run.add_argument("--limit", type=positive, help="maximum input frames")
    run.add_argument("--fps", type=float, help="override capture clock")
    run.add_argument("--skeleton", action="store_true")
    run.add_argument("--blur", action="store_true")
    run.add_argument("--threshold", type=float, help="default 0.50 in demo or rolling; 0 otherwise")
    run.add_argument(
        "--ava-labels", type=Path, help="full AVA 80-class pbtxt; requires AVA weights"
    )
    run.add_argument(
        "--yolo", nargs=2, metavar=("CFG", "WEIGHTS"), help="YOLOv3 human detector comparison"
    )
    run.add_argument(
        "--objects", nargs=2, metavar=("CFG", "WEIGHTS"), help="YOLOv3 object context for IA"
    )
    prep = sub.add_parser("prepare", help="form the NTU 12-class dataset")
    prep.add_argument("root", type=Path)
    prep.add_argument("--split", choices=("clip", "subject"), default="clip")
    fit = sub.add_parser("train", help="train a 12-class model")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--steps", type=positive, default=100000)
    fit.add_argument("--period", type=positive, default=10000)
    fit.add_argument("--lr", type=float, default=0.000125, help="base learning rate")
    fit.add_argument("--warmup", type=int, default=2000, help="warmup steps (0 disables)")
    fit.add_argument(
        "--backbone", action="store_true", help="initialize from upstream SlowFast backbone"
    )
    val = sub.add_parser("validate", help="score NTU clips with annotated proposals")
    val.add_argument("--batch-size", type=positive, default=2)
    replay = sub.add_parser("replay", help="evaluate an existing prediction CSV")
    replay.add_argument("predictions", type=Path)
    for p in (run, prep, val):
        p.add_argument("--models", type=Path, help="OpenPose models folder")
        p.add_argument("--height", type=positive, default=368)
        p.add_argument("--native", action="store_true", help="use installed pyopenpose")
    for p in (prep, fit, val, replay):
        p.add_argument("--out", type=Path, required=True)
    for p in (run, prep, fit, val):
        p.add_argument("--device", choices=("cpu", "cuda"))
        p.add_argument("--seed", type=int, default=2)
    for p in (run, fit, val):
        p.add_argument("--weights", required=True, type=Path)
        p.add_argument("--profile", required=True, choices=PROFILES)
    for p in (fit, val, replay):
        p.add_argument("--val", required=True, type=Path)
    for p in (fit, val):
        p.add_argument("--clips", required=True, type=Path)
    return cli


def main():
    cli = parser()
    a = cli.parse_args()
    if a.cmd == "replay":
        report(evaluate(annotations(a.val), a.predictions), a.out)
        return
    import torch

    from .action import Action
    from .dataset import prepare
    from .demo import SavedBoxes
    from .detectors import Native, Yolo, ava_labels
    from .experiment import train, validate
    from .pose import Pose
    from .video import process

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    detector = None
    if a.cmd == "video":
        camera = a.source.startswith("camera:")
        if camera and not a.source[7:].isdecimal():
            cli.error("A camera source requires a nonnegative index, e.g. camera:0")
        if a.rolling:
            if not a.profile.endswith("_baseline") or a.ava_labels or a.objects:
                cli.error("--rolling requires a 12-class Baseline without object context")
            a.live = True
        if a.output is None and not (a.preview and (camera or a.live)):
            cli.error("Supply a new .mp4 filename or use live mode with --preview")
        if a.centered and (a.live or camera):
            cli.error("Live video requires causal timing; remove --centered")
        if a.threshold is None:
            a.threshold = 0.5 if a.paper_demo or a.rolling else 0.0
        if not 0 <= a.threshold <= 1:
            cli.error("Expected threshold in [0,1]")
        if a.paper_demo and (not a.profile.endswith("_baseline") or a.ava_labels or a.objects):
            cli.error("--paper-demo requires a 12-class ResNet-50 or ResNet-101 Baseline")
        if a.paper_demo and (a.centered or a.live or camera):
            cli.error("--paper-demo supplies its own timing for recorded video")
        if a.legacy_slots and not a.pose_json:
            cli.error("--legacy-slots is for --pose-json replay only")
        if a.pose_json and (
            not a.paper_demo or a.models or a.yolo or a.skeleton or a.native or a.blur
        ):
            cli.error(
                "Use --pose-json with --paper-demo instead of a detector or keypoint overlays"
            )
    if a.cmd == "train" and (not math.isfinite(a.lr) or a.lr <= 0 or a.warmup < 0):
        cli.error("Use a positive learning rate and nonnegative warmup")
    if a.cmd in ("prepare", "video") or (a.cmd == "validate" and (a.models or a.native)):
        if getattr(a, "pose_json", None):
            detector = SavedBoxes(a.pose_json)
        elif getattr(a, "yolo", None):
            if a.native or a.skeleton or a.blur:
                cli.error("--native, --skeleton and --blur require OpenPose")
            detector = Yolo(*a.yolo)
        else:
            if not a.models:
                cli.error("Specify --models pointing at the OpenPose models folder")
            detector = (Native if a.native else Pose)(
                a.models, device, a.height, getattr(a, "blur", False)
            )
        if a.cmd == "prepare":
            prepare(a.root, a.out, detector, a.seed, a.split)
            return
    model = Action(
        a.profile,
        a.weights,
        device,
        backbone=getattr(a, "backbone", False),
        ava=bool(getattr(a, "ava_labels", None)),
    )
    if a.cmd == "video":
        source = int(a.source[7:]) if camera else a.source
        labels = ava_labels(a.ava_labels) if a.ava_labels else LABELS
        obj = Yolo(*a.objects).detect if a.objects else None
        process(
            source,
            a.output,
            detector,
            model,
            labels,
            stream=camera or a.stream,
            live=camera or a.live,
            rolling=a.rolling,
            fps=a.fps,
            limit=a.limit,
            skeleton=a.skeleton,
            redact=a.blur,
            threshold=a.threshold,
            object_detector=obj,
            centered=a.centered,
            preview=a.preview,
            paper_demo=a.paper_demo,
            legacy_slots=a.legacy_slots,
        )
    elif a.cmd == "validate":
        validate({a.profile: model}, a.clips, annotations(a.val), a.out, a.batch_size, detector)
    elif a.cmd == "train":
        model.cfg.SOLVER.BASE_LR = a.lr
        model.cfg.SOLVER.WARMUP_ITERS = a.warmup
        train(model, a.profile, a.clips, a.train, a.val, a.out, a.steps, a.period, a.seed)


if __name__ == "__main__":
    main()
