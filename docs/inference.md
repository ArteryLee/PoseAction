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

## Timing measurements

We tested the two [v1.0.0 checkpoints](../README.md#model-weights) on one
Windows 11 Pro for Workstations PC with a GeForce RTX 5090, Ryzen 9 9950X3D,
Python 3.11.14, PyTorch 2.9.1 (CUDA 13.0), torchvision 0.24.1 and OpenCV 4.12.0.
Both models used CUDA, four PyTorch CPU threads, fresh BODY_25 poses at height
368, tracking, skeletons and a 0.50 label threshold. Timings exclude model
loading and warm-up.

### Offline video

We ran the [file examples](#video-files) once per model on each of the five
fall videos after a 135-frame warm-up per model. All inputs were 640 × 360
H.264 MP4 files at 25 FPS. Unlike the paired score replay above, this test
recomputed poses on every frame. The two passes include decoding, pose detection,
tracking, 64-frame action windows with a seven-frame stride, drawing skeletons
and labels, and writing MP4 and JSONL files.

| Video | Frames | Duration (s) | Input size (MB) | ResNet-50 FPS | ResNet-101 FPS |
|---|---:|---:|---:|---:|---:|
| 1 | 508 | 20.32 | 0.938 | 49.04 | 45.51 |
| 2 | 492 | 19.68 | 0.888 | 51.61 | 48.98 |
| 3 | 727 | 29.08 | 1.403 | 44.71 | 41.33 |
| 4 | 482 | 19.28 | 0.854 | 59.08 | 54.49 |
| 5 | 525 | 21.00 | 0.971 | 53.13 | 48.78 |
| **All five** | **2,734** | **109.36** | **5.054** | **50.45** | **46.81** |

Combined FPS is total source frames divided by total elapsed processing time.
ResNet-50 took 54.19 s (2.02× playback speed) and ResNet-101 took 58.40 s
(1.87×). We synchronized CUDA before and after each file. The output videos
still play at the original 25 FPS. MB denotes 1,000,000 bytes.

### Online webcam

We ran two separate 40-second trials with the same rest, fanning and stretching
prompts. A HIK 2K Camera supplied 1280 × 720 MJPEG at a requested 30 FPS
(29.93 FPS measured in both trials). A local preview used FFmpeg/DirectShow
for capture, PoseAction's `rolling_pipeline` for scoring and a full-screen
Tkinter display. The CLI uses OpenCV for capture and preview, so display
timings can differ. Neither trial wrote video.

| Measurement | ResNet-50 | ResNet-101 |
|---|---:|---:|
| Frames previewed / captured | 1,199 / 1,200 | 1,200 / 1,200 |
| Preview FPS | 29.95 | 29.96 |
| Classified windows | 142 | 143 |
| New score updates on a matching track | 142 | 142 |
| First score after first decoded frame | 2.313 s | 2.312 s |

The following times are **median / 95th percentile**, in milliseconds.

| Interval | ResNet-50 (ms) | ResNet-101 (ms) |
|---|---:|---:|
| Decoded frame to preview update | 24.37 / 46.15 | 24.21 / 44.86 |
| Classification of one 64-frame window | 135.29 / 144.14 | 151.89 / 163.57 |
| Between successive score updates | 268.10 / 286.48 | 267.25 / 297.62 |
| Last frame of window to result on preview | 170.00 / 185.74 | 190.38 / 203.95 |
| Scored pose to result on preview | 1,205.95 / 1,228.86 | 1,228.90 / 1,246.73 |

The preview draws each frame while a worker classifies the latest window.
At 30 FPS, a new window is due every eight frames. We count each new score
once when it reaches a matching track, including scores below the label
threshold. Reusing it on later frames does not count as another update.
Classification includes preprocessing and returning scores to the CPU.
The last two intervals overlap: the scored pose is at index 32 of 64, so the
longer interval includes about 1.03 s waiting for the last 31 frames. Timing
starts after frame decoding and ends at the application update; it excludes
camera and monitor delays. This does not measure time from an event to an alert.

### Same input for both models

As a separate check, we replayed the same 1,080 frames at 1280 × 720 and
30 FPS through both rolling workers. The 36-second stream combined six
fanning and six stretching clips from NTU, each resampled from 25 FPS.
Both models rendered at 30.00 FPS and classified 128 windows. Median
classification took 145.10 ms for ResNet-50 and 167.35 ms for ResNet-101.
Of those 128 windows, 101 and 100, respectively, produced a score that
reached a matching track. A track can disappear when the scene changes.
This replay used predecoded frames without a camera or GUI. Its FPS reflects
the input rate, not maximum throughput.
