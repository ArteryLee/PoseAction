# Offline and online recognition

Complete [setup](setup.md) and run these examples from the repository root.
Use a new filename on each run. `--device cpu` forces CPU inference. Otherwise
the program uses CUDA when available. Use `--height 256` to reduce pose cost
from the default height of 368 pixels.

## Video files

```sh
python -m poseaction video input.mp4 runs/r50.mp4 --models models --profile resnet50_4x16f_baseline --weights weights/poseaction-r50-demo.pth --paper-demo --skeleton
python -m poseaction video input.mp4 runs/r101.mp4 --models models --profile resnet101_8x8f_baseline --weights weights/poseaction-r101.pth --paper-demo --skeleton
```

The MP4 is silent. The adjacent JSONL contains one record per frame, even
when no person was found. It includes frame index, time, local track IDs,
pixel `[left,top,right,bottom)` boxes, landmarks, and available scores in
[label order](../poseaction/__init__.py). IDs can change after occlusion.
`--blur` uses the optional face model with a body-based fallback. Missed
detections can expose faces and the sidecar still contains landmarks.

| Timing | Use |
|---|---|
| Default | Two passes over a file longer than one second. Resample each second to 64 inputs; use its last frame for person boxes. |
| `--stream` | One pass with buffered output. Combine with `--paper-demo` to avoid a second decode. |
| `--centered` | Use 64 frames around the midpoint of each second with edge padding. Requires lookahead. |
| `--paper-demo` | For the two baselines, score complete 64-frame windows only. Start at frame 32, then step by `ceil(fps / 4)` frames. Requires lookahead. |
| `--live` | Draw current frames with the last completed one-second prediction for each matching track. Camera inputs select this mode automatically. |
| `--rolling` | Live baseline variant. The worker takes the newest 64 frames, using position 32 for person boxes. Schedule at most four times per second. Skip pending work rather than accumulating a queue. |

`--threshold` hides weak labels but retains all scores. It defaults to 0.50
for `--rolling` and `--paper-demo`, and 0 otherwise. Source frame numbers
are zero-based. In rolling mode, `prediction_second` records the end of the
window and `prediction_frame` identifies the earlier pose. At 30 fps, the
first score needs about 2.13 seconds of frames plus processing. A later
label describes a pose at least 31 frames behind the preview.

## Camera and stream

```sh
python -m poseaction video camera:0 --models models --profile resnet101_8x8f_baseline --weights weights/poseaction-r101.pth --rolling --preview --skeleton
python -m poseaction video "rtsp://camera.example/stream" runs/stream.mp4 --live --models models --profile resnet101_8x8f_baseline --weights weights/poseaction-r101.pth --threshold 0.5 --limit 900
```

Replace the index or URL with your own source. For live preview without
recording, omit the output path. Add an MP4 path after the source to record.
Use Q or Esc in the preview to stop. `--limit` counts input frames.
`--fps 30` overrides incorrect source metadata; it does not change capture speed.
Use the actual capture rate. Leave enough space for the full movement.

## Python integration

This example scores one 64-frame clip. Keep the models loaded across calls.
The input is BGR, and `Action.window` expects normalized XYXY boxes.

```python
import cv2
import numpy as np
import torch

from poseaction import LABELS
from poseaction.action import Action
from poseaction.pose import Pose

device = "cuda" if torch.cuda.is_available() else "cpu"
pose = Pose("models", device)
model = Action("resnet101_8x8f_baseline", "weights/poseaction-r101.pth", device)
cap = cv2.VideoCapture("input.mp4")
frames = []
try:
    for _ in range(64):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Expected at least 64 frames")
        frames.append(frame)
finally:
    cap.release()

people = pose(frames[32])
if people:
    h, w = frames[32].shape[:2]
    boxes = np.array([p["box"] for p in people]) / [w, h, w, h]
    for person, row in zip(people, model.window(frames, boxes, second=1), strict=True):
        label = LABELS[row.argmax()] if row.max() >= 0.5 else "below threshold"
        print(person["box"], label, float(row.max()))
```

For synchronized tracking and overlays, use `poseaction.video.process` or
the CLI. The original demo interprets integer rectangle endpoints slightly
differently; use `--paper-demo` for the historical comparison.

## Five fall examples

The paired runs used the same saved OpenPose proposals, 64-frame windows and
0.50 display threshold. These are **peak fall scores**, including proposals
that did not correspond to people. They are not detection rates.

| Case | R50 | R101 | Observation |
|---|---:|---:|---|
| 1 | .252 | .771 | Only R101 labeled the person falling. |
| 2 | .601 | .986 | First displayed fall: 14.44 s vs 13.88 s. |
| 3 | .773 | .920 | Both labeled a partial view at 23.68 s. |
| 4 | .929 | .441 | Only R50 displayed a fall. |
| 5 | .683 | .204 | Both missed the subject. R50 scored a table pedestal. |

For a paired replay on your own recording, replace `--models models` and
`--skeleton` in both file examples with `--pose-json boxes.json`. Supply
one entry per frame, for example `{"0": null, "1": [[20,30,140,210]], "2": []}`.
Use consecutive zero-based keys and pixel XYXY boxes. Add `--legacy-slots`
only to reproduce the original Figure 18 display by box order. Slots can
change people. Fresh detections and tracking can give different scores.
The source videos and boxes are not distributed here.

The visual comparisons in the README instead use upstream AVA models. For
that task, pass a complete matching 80-class [AlphAction checkpoint](https://github.com/MVIG-SJTU/AlphAction/blob/master/MODEL_ZOO.md)
and `--ava-labels ava_action_list_v2.2.pbtxt` in place of the 12-class
checkpoint and demo timing. Use `--yolo CFG WEIGHTS` in place of `--models`
for the alternate detector. These external assets are not included.
