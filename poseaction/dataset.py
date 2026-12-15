"""NTU RGB input, temporal extension, class-stratified splits and annotations."""

import csv
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

from . import CODES
from .metrics import label

# AVA-style timestamp 1 is the start of segment 1. The action backbone
# independently takes a central temporal crop of the three segments.
KEYFRAME = 25


def read_video(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if not frames or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot decode {path}")
        return frames, fps
    finally:
        cap.release()


def clip(folder, name, time, single=False):
    segments = [time] if single else [time - 1, time, time + 1]
    frames = []
    for i in segments:
        path = Path(folder) / name / f"{i}.mp4"
        section, fps = read_video(path)
        if len(section) != 25 or abs(fps - 25) > 0.01:
            raise ValueError(f"Expected 25 frames at 25 fps in {path}")
        frames.extend(section)
    return frames


def indices(count, fps):
    """Algorithm 1 in time units, followed by nearest-frame sampling at 25 Hz."""
    if count < 1 or fps <= 0:
        raise ValueError("Expected nonempty video and positive frame rate")
    lead = max(0, round(2 * fps) - count)
    total = max(75, round(count * 25 / fps))
    return np.clip(np.floor(np.arange(total) * fps / 25 + 0.5).astype(int) - lead, 0, count - 1)


def write_split(out, name, records):
    images, annotations = [], []
    with (out / f"{name}.csv").open("x", newline="") as f:
        rows = csv.writer(f)
        for i, (movie, box) in enumerate(records, 1):
            cls = label(movie)
            rows.writerow([movie, 1, *box, cls, 0])
            x, y, r, b = np.array(box) * [640, 360, 640, 360]
            key = i * 100 + 1
            images.append(
                dict(
                    id=key,
                    movie=movie,
                    timestamp=1,
                    height=360,
                    width=640,
                    img_path=f"{movie}/1.jpg",
                    video_path=f"{movie}/1.mp4",
                )
            )
            annotations.append(
                dict(
                    id=key,
                    image_id=key,
                    person_id=0,
                    category_id=1,
                    action_ids=[cls],
                    bbox=[x, y, r - x, b - y],
                    area=(r - x) * (b - y),
                )
            )
    data = dict(images=images, annotations=annotations, categories=[dict(id=1, name="person")])
    (out / f"{name}.json").write_text(json.dumps(data))


def split_records(groups, seed, split):
    train, val = [], []
    rng = random.Random(seed)
    if split == "subject":
        subjects = sorted({name[8:12] for rows in groups.values() for name, _ in rows})
        if len(subjects) < 2:
            raise ValueError("A subject split requires at least two performers")
        reserved = set(rng.sample(subjects, max(1, round(len(subjects) * 0.2))))
        for rows in groups.values():
            for row in rows:
                (val if row[0][8:12] in reserved else train).append(row)
    else:
        for rows in groups.values():
            rows = rows.copy()
            rng.shuffle(rows)
            cut = min(len(rows) - 1, max(1, round(len(rows) * 0.2))) if rows else 0
            val.extend(rows[:cut])
            train.extend(rows[cut:])
    return train, val


def prepare(root, out, pose, seed, split="clip"):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    groups = {i: [] for i in range(1, 13)}
    rejected = {}
    seen = set()
    for path in sorted(Path(root).rglob("*")):
        if path.suffix.lower() not in (".avi", ".mp4"):
            continue
        movie = path.stem.removesuffix("_rgb")
        if (
            not re.fullmatch(r"S\d{3}C\d{3}P\d{3}R\d{3}A\d{3}", movie)
            or int(movie[-3:]) not in CODES
        ):
            continue
        if movie in seen:
            raise ValueError(f"Duplicate movie: {movie}")
        seen.add(movie)
        frames, fps = read_video(path)
        ix = indices(len(frames), fps)
        offset = (len(ix) - 75) // 2
        video = [
            cv2.resize(frames[j], (640, 360), interpolation=cv2.INTER_AREA)
            for j in ix[offset : offset + 75]
        ]
        people = pose(video[KEYFRAME])
        if len(people) != 1:
            rejected[movie] = len(people)
            continue
        box = np.round(np.array(people[0]["box"]) / [640, 360, 640, 360], 3).tolist()
        groups[label(movie)].append((movie, box))
        folder = out / "clips" / movie
        folder.mkdir(parents=True)
        if not cv2.imwrite(str(folder / "1.jpg"), video[KEYFRAME]):
            raise OSError(folder)
        for k in range(3):
            writer = cv2.VideoWriter(
                str(folder / f"{k}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360)
            )
            if not writer.isOpened():
                raise OSError(f"Cannot write MP4 in {folder}")
            try:
                for frame in video[k * 25 : k * 25 + 25]:
                    writer.write(frame)
            finally:
                writer.release()
    if not seen:
        raise ValueError(f"No NTU videos from the 12 classes in {root}")
    train, val = split_records(groups, seed, split)
    write_split(out, "train", train)
    write_split(out, "val", val)
    (out / "rejected.json").write_text(json.dumps(rejected))
    print(f"train={len(train)} val={len(val)} rejected={len(rejected)}")
