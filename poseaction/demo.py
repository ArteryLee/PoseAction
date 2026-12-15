"""Reconstruct the preprint's video sampling clock independently of live inference."""

import json
import math
from collections import deque
from pathlib import Path


class SavedBoxes:
    """Read the original OpenPose frame -> pixel boxes JSON, with no action data."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(data, dict) or set(data) != {str(i) for i in range(len(data))}:
            raise ValueError("Expected consecutive zero-based frame keys in pose JSON")
        self.frames = [data[str(i)] for i in range(len(data))]

    def people(self, index, shape):
        if index >= len(self.frames):
            raise ValueError(f"Pose JSON ends before frame {index}")
        boxes = self.frames[index]
        if boxes is None:
            return []
        h, w = shape[:2]
        if not isinstance(boxes, list):
            raise ValueError(f"Expected a box list or null at frame {index}")
        result = []
        for slot, box in enumerate(boxes, 1):
            if not (
                isinstance(box, list)
                and len(box) == 4
                and all(type(n) is int for n in box)
                and 0 <= box[0] < box[2] <= w
                and 0 <= box[1] < box[3] <= h
            ):
                raise ValueError(f"Invalid pixel box at frame {index}, slot {slot}")
            result.append(dict(box=box, points={}, slot=slot))
        return result


def demo_pipeline(records, fps, action, labels, threshold):
    """First center 32, then the first frame at least 250 ms after the last.

    Emit frames before the first center and after the last without padding input.
    Retain scores only until the next scheduled update, even after a pose dropout.
    """
    stride = math.ceil(fps / 4)
    window = deque(maxlen=64)
    last = {}
    next_center = 32
    for item in records:
        window.append(item)
        if len(window) < 64:
            continue
        index, _, people = window[32]
        if index == 32:
            yield list(window)[:32], {}
        if index == next_center:
            next_center += stride
            last = {}
            if people:
                scores = action.demo_window([f for _, f, _ in window], [p["box"] for p in people])
                for person, row in zip(people, scores, strict=True):
                    best = int(row.argmax())
                    data = dict(scores=row.tolist(), prediction_frame=index)
                    if row[best] >= threshold:
                        data.update(label=labels[best], confidence=float(row[best]))
                    last[person["id"]] = data
        yield [window[32]], last
    if len(window) < 64:
        raise ValueError("Paper demo requires at least 64 frames")
    for item in list(window)[33:]:
        yield [item], last if item[0] < next_center else {}
