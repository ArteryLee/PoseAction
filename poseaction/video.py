"""Bounded streaming and two-pass file processing with short-lived person IDs."""

import json
import math
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from .demo import SavedBoxes, demo_pipeline
from .metrics import iou
from .pose import LIMBS


class Tracker:
    """Greedy one-to-one matching. These IDs are local to a shot, not identities."""

    def __init__(self, max_gap):
        self.active = {}
        self.next_id = 0
        self.gap = max_gap

    def update(self, people, index):
        self.active = {k: v for k, v in self.active.items() if index - v[0] <= self.gap + 1}
        candidates = [
            (iou(p["box"], box), i, k)
            for i, p in enumerate(people)
            for k, (_, box) in self.active.items()
        ]
        used = set()
        for score, i, k in sorted(candidates, reverse=True):
            if score >= 0.25 and k not in used and "id" not in people[i]:
                people[i]["id"] = k
                used.add(k)
        for p in people:
            if "id" not in p:
                p["id"] = self.next_id
                self.next_id += 1
            self.active[p["id"]] = index, p["box"]
        return people


def blur(frame, person):
    """Use face landmarks; expand to a body-based fallback on missed faces."""
    pts = person["points"]
    face = person.get("face", [])
    left, t, r, b = person["box"]
    if len(face) >= 5:
        x, y, w, h = cv2.boundingRect(np.int32(face))
        pad = max(6, int(max(w, h) * 0.45))
        left, t, r, b = x - pad, y - pad, x + w + pad, y + h + pad
    else:
        head = [pts[k][:2] for k in (0, 15, 16, 17, 18) if k in pts]
        if head:
            x, y = np.mean(head, axis=0)
            pad = max(12, max(r - left, b - t) * 0.18, np.ptp(head, axis=0).max())
            left, t, r, b = map(int, (x - pad, y - pad, x + pad, y + pad))
        else:
            pad = max(12, int(max(r - left, b - t) * 0.25))
            left, t, r, b = left - pad, t - pad, r + pad, b + pad
    crop = frame[max(0, t) : b, max(0, left) : r]
    if crop.size:
        crop[:] = cv2.GaussianBlur(crop, (0, 0), max(6, min(crop.shape[:2]) / 7))


def render(frame, people, skeleton, redact):
    if redact:
        for p in people:
            blur(frame, p)
    for p in people:
        if skeleton:
            pts = p["points"]
            for a, b, _ in LIMBS:
                if a in pts and b in pts:
                    cv2.line(
                        frame,
                        tuple(map(int, pts[a][:2])),
                        tuple(map(int, pts[b][:2])),
                        (255, 195, 60),
                        2,
                        cv2.LINE_AA,
                    )
        left, t, r, b = p["box"]
        tag = f"slot {p['slot']}" if p.get("legacy_slot") else f"#{p['id']}"
        if "label" in p:
            tag += f" {p['label']} {p['confidence']:.2f}"
        color = (115, 235, 165)
        cv2.rectangle(frame, (left, t), (r - 1, b - 1), color, 2)
        scale = min(0.75, max(0.43, frame.shape[1] / 1400))
        width, height = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
        x, y = max(0, min(left, frame.shape[1] - width - 8)), max(t - 3, height + 6)
        cv2.rectangle(frame, (x, y - height - 6), (x + width + 7, y + 3), color, -1)
        cv2.putText(
            frame,
            tag,
            (x + 3, y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 30, 35),
            1,
            cv2.LINE_AA,
        )


def classify(action, batch, second, labels, threshold, object_detector=None, context=None):
    _, frame, people = batch[-1 if context is None else len(batch) // 2]
    if not people:
        return {}
    h, w = frame.shape[:2]
    boxes = np.array([p["box"] for p in people]) / [w, h, w, h]
    obj = object_detector(frame)[1] if object_detector else None
    frames = [f for _, f, _ in batch] if context is None else context
    scores = action.window(frames, boxes, second, obj)
    results = {}
    for p, row in zip(people, scores, strict=True):
        best = int(row.argmax())
        data = {"scores": row.tolist(), "prediction_second": second}
        if row[best] >= threshold:
            data.update(label=labels[best], confidence=float(row[best]))
        results[p["id"]] = data
    return results


def windows(records, fps):
    """Use absolute frame boundaries to avoid drift at fractional frame rates."""
    batch = []
    second = 1
    for index, frame, people in records:
        batch.append((index, frame, people))
        if index + 1 >= round(second * fps):
            yield second, batch
            batch = []
            second += 1
    if batch:
        yield None, batch


def contexts(records, fps, centered):
    """Supply 64 actual frames around each keyframe when using demo timing."""
    chunks = iter(windows(records, fps))
    past, queue = [], []
    while queue or (first := next(chunks, None)) is not None:
        if not queue:
            queue.append(first)
        second, batch = queue.pop(0)
        context = None
        if centered and second is not None:
            middle = len(batch) // 2
            future = [f for _, f, _ in batch[middle:]]
            for _, chunk in queue:
                future.extend(f for _, f, _ in chunk)
            while len(future) < 32:
                item = next(chunks, None)
                if item is None:
                    break
                queue.append(item)
                future.extend(f for _, f, _ in item[1])
            before = past + [f for _, f, _ in batch[:middle]]
            context = ([before[0] if before else future[0]] * 32 + before)[-32:]
            context += (future + [future[-1]] * 32)[:32]
            past = (past + [f for _, f, _ in batch])[-32:]
        yield second, batch, context


def pipeline(records, fps, action, labels, threshold, object_detector=None, centered=False):
    """Keep one action job in flight during pose detection of the next second."""
    last = {}
    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        for second, batch, context in contexts(records, fps, centered):
            if pending:
                previous, job = pending
                last = job.result()
                yield previous, last
                pending = None
            if second is None:
                yield batch, last
            else:
                job = worker.submit(
                    classify, action, batch, second, labels, threshold, object_detector, context
                )
                pending = batch, job
        if pending:
            previous, job = pending
            yield previous, job.result()


def live_pipeline(records, fps, action, labels, threshold, object_detector=None):
    """Render immediately. Keep one outstanding job and only reuse its labels on matching IDs."""
    batch, last, job = [], {}, None
    second = 1
    with ThreadPoolExecutor(max_workers=1) as worker:
        for index, frame, people in records:
            if job is not None and job.done():
                last, job = job.result(), None
            batch.append((index, frame, people))
            if index + 1 >= round(second * fps):
                if job is not None:
                    # Bound latency if an unusually slow inference spans an entire window.
                    last = job.result()
                job = worker.submit(
                    classify, action, batch, second, labels, threshold, object_detector
                )
                batch = []
                second += 1
            yield [(index, frame, people)], last
        if job is not None:
            job.result()


def rolling_pipeline(records, fps, action, labels, threshold):
    """Score the midpoint of the last 64 frames while rendering current frames."""
    history = deque(maxlen=64)
    last, pending = {}, None
    due = 63
    with ThreadPoolExecutor(max_workers=1) as worker:
        for record in records:
            index = record[0]
            if pending is not None and pending[0].done():
                job, keyframe = pending
                last = job.result()
                for result in last.values():
                    result["prediction_frame"] = keyframe
                pending = None
            history.append(record)
            # Don't queue stale windows if inference is slower than capture.
            if len(history) == 64 and index >= due and pending is None:
                batch = list(history)
                job = worker.submit(
                    classify,
                    action,
                    batch,
                    (index + 1) / fps,
                    labels,
                    threshold,
                    context=[r[1] for r in batch],
                )
                pending = job, batch[32][0]
                due = index + math.ceil(fps / 4)
            yield [record], last
        if pending is not None:
            pending[0].result()


def process(
    source,
    output,
    detector,
    action,
    labels,
    *,
    stream=False,
    fps=None,
    limit=None,
    skeleton=False,
    redact=False,
    threshold=0.0,
    object_detector=None,
    centered=False,
    preview=False,
    live=False,
    rolling=False,
    paper_demo=False,
    legacy_slots=False,
):
    started = time.perf_counter()
    saved = isinstance(detector, SavedBoxes)
    if rolling and (not live or object_detector):
        raise ValueError("Rolling windows require live mode without object context")
    if output is None and not (live and preview):
        raise ValueError("Only live preview can run without an output path")
    if paper_demo and (live or centered or isinstance(source, int) or object_detector):
        raise ValueError("Paper demo requires file timing without object context")
    if saved and (not paper_demo or skeleton or redact):
        raise ValueError("Saved proposals require paper demo without keypoint overlays")
    if legacy_slots and not saved:
        raise ValueError("Legacy slot display requires saved OpenPose proposals")
    if live and centered:
        raise ValueError("Live output cannot use centered lookahead")
    if isinstance(source, int) and not (stream or live):
        raise ValueError("Use --stream with a camera")
    if preview and hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        raise RuntimeError("--preview requires desktop opencv-python instead of the headless build")
    if hasattr(action, "memory"):
        action.memory.clear()
    if output is not None:
        output = Path(output)
        trace = output.with_suffix(".jsonl")
        if output.suffix.lower() != ".mp4" or output.exists() or trace.exists():
            raise ValueError("Choose a new .mp4 output path (including its .jsonl sidecar)")
        output.parent.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(source)
    writer = None
    count = hits = 0
    try:
        if not cap.isOpened():
            raise OSError("Cannot open video source")
        fps = cap.get(cv2.CAP_PROP_FPS) if fps is None else fps
        if not math.isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError("Invalid capture rate: specify --fps between 1 and 240")
        tracker = Tracker(round(0.15 * fps))

        def records(cache=None):
            index = 0
            while limit is None or index < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if saved:
                    people = detector.people(index, frame.shape)
                    if legacy_slots:
                        # Original visualizer indexed detections by their position
                        # within each frame. These slots do not identify subjects.
                        for p in people:
                            p.update(id=p["slot"], legacy_slot=True)
                    else:
                        people = tracker.update(people, index)
                elif cache is None:
                    people = tracker.update(detector(frame), index)
                else:
                    people = json.loads(cache.readline())
                    for p in people:
                        p["points"] = {int(k): v for k, v in p["points"].items()}
                yield index, frame, people
                index += 1

        single_pass = stream or live or saved
        with (
            nullcontext() if single_pass else tempfile.TemporaryFile("w+t") as cache,
            nullcontext() if output is None else trace.open("x", encoding="utf8") as log,
        ):
            if single_pass:
                frames = records()
            else:
                total = 0
                for _, _, people in records():
                    cache.write(json.dumps(people) + "\n")
                    total += 1
                if total <= fps:
                    raise ValueError("Offline mode requires more than one second of video")
                cap.release()
                cap = cv2.VideoCapture(source)
                cache.seek(0)
                frames = records(cache)
            args = frames, fps, action, labels, threshold, object_detector
            if paper_demo:
                outputs = demo_pipeline(frames, fps, action, labels, threshold)
            elif rolling:
                outputs = rolling_pipeline(frames, fps, action, labels, threshold)
            else:
                outputs = live_pipeline(*args) if live else pipeline(*args, centered)
            for batch, results in outputs:
                for index, frame, people in batch:
                    h, w = frame.shape[:2]
                    if not count:
                        size = w, h
                    if output is not None and writer is None:
                        writer = cv2.VideoWriter(
                            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
                        )
                        if not writer.isOpened():
                            raise OSError("Cannot create MP4 output")
                    if size != (w, h):
                        raise ValueError("Video resolution changed")
                    # The next centered clip or live worker may still need the raw camera data.
                    if centered or live or paper_demo:
                        frame = frame.copy()
                    people = [{**p, **results.get(p["id"], {})} for p in people]
                    render(frame, people, skeleton, redact)
                    if writer is not None:
                        writer.write(frame)
                        log.write(
                            json.dumps(
                                dict(frame=index, time=index / fps, people=people), allow_nan=False
                            )
                            + "\n"
                        )
                    count += 1
                    hits += len(people)
                    if preview:
                        cv2.imshow("PoseAction", frame)
                        if cv2.waitKey(1) & 255 in (27, ord("q")):
                            return
                if log is not None:
                    log.flush()
            if saved and count != min(len(detector.frames), limit or len(detector.frames)):
                raise ValueError("Frame count differs from saved OpenPose proposals")
            if not count or (not (stream or live or saved) and count != total):
                raise OSError("Video decode incomplete")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
    elapsed = max(time.perf_counter() - started, 1e-9)
    print(f"{count} frames; {hits} person detections; {count / elapsed:.2f} processing fps")
