"""OpenPose BODY_25 and face inference without a Caffe or pyopenpose runtime."""

import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# BODY_25 limb endpoints and corresponding X affinity channel (Y follows X).
LIMBS = [
    (1, 8, 0),
    (1, 2, 14),
    (1, 5, 22),
    (2, 3, 16),
    (3, 4, 18),
    (5, 6, 24),
    (6, 7, 26),
    (8, 9, 6),
    (9, 10, 2),
    (10, 11, 4),
    (8, 12, 8),
    (12, 13, 10),
    (13, 14, 12),
    (1, 0, 30),
    (0, 15, 32),
    (15, 17, 36),
    (0, 16, 34),
    (16, 18, 38),
    (2, 17, 20),
    (5, 18, 28),
    (14, 19, 40),
    (19, 20, 42),
    (14, 21, 44),
    (11, 22, 46),
    (22, 23, 48),
    (11, 24, 50),
]


class OpenPoseNet:
    """Execute the two specific deploy graphs, whose convolutions preserve size."""

    def __init__(self, folder, filename, device):
        proto = folder / "pose_deploy.prototxt"
        weights = folder / filename
        if not weights.is_file():
            raise FileNotFoundError(weights)
        net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        self.layers = []
        self.device = device
        self.dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        text = re.sub(r"#.*", "", proto.read_text())
        blocks = re.split(r"\blayer\s*\{", text)[1:]
        for name, block in zip(net.getLayerNames(), blocks, strict=True):
            layer = net.getLayer(name)
            if layer.type != re.search(r'type:\s*"([^"]+)"', block)[1]:
                raise ValueError(f"Unexpected deploy graph at {name}")
            blobs = [torch.from_numpy(b).to(device=device, dtype=self.dtype) for b in layer.blobs]
            inputs = re.findall(r'bottom:\s*"([^"]+)"', block)
            output = re.search(r'top:\s*"([^"]+)"', block)[1]
            self.layers.append((layer.type, inputs, output, blobs))

    @torch.inference_mode()
    def __call__(self, bgr):
        x = torch.as_tensor(bgr, device=self.device).permute(2, 0, 1)[None].to(self.dtype)
        values = {"image": (x - 128) / 256}
        for op, names, top, blobs in self.layers:
            x = values[names[0]]
            if op == "Convolution":
                w, b = blobs
                x = F.conv2d(x, w, b.flatten(), padding=w.size(-1) // 2)
            elif op == "Pooling":
                x = F.max_pool2d(x, 2)
            elif op == "ReLU":
                x = F.relu(x)
            elif op == "PReLU":
                x = F.prelu(x, blobs[0].flatten())
            elif op == "Concat":
                x = torch.cat([values[k] for k in names], dim=1)
            else:
                raise ValueError(f"Unsupported OpenPose graph operator: {op}")
            values[top] = x
        return x[0].float().cpu().numpy()


def decode(maps, threshold=0.1):
    """Link heatmap peaks with positive part affinity along each candidate limb."""
    peaks = []
    for m in maps[:25]:
        y, x = np.where((m > threshold) & (m == cv2.dilate(m, np.ones((3, 3), np.uint8))))
        best = np.argsort(-m[y, x])[:64]
        points = []
        for i in best:
            r, c = y[i], x[i]
            patch = np.s_[
                max(0, r - 1) : min(r + 2, m.shape[0]), max(0, c - 1) : min(c + 2, m.shape[1])
            ]
            weights = m[patch].clip(min=0)
            yy, xx = np.mgrid[patch]
            points.append(
                (
                    float((xx * weights).sum() / weights.sum()),
                    float((yy * weights).sum() / weights.sum()),
                    float(m[r, c]),
                )
            )
        peaks.append(points)
    groups = []
    for a, b, k in LIMBS:
        if not peaks[a] or not peaks[b]:
            continue
        start = np.array(peaks[a])[:, None, :2]
        end = np.array(peaks[b])[None, :, :2]
        vector = end - start
        unit = vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-6)
        pos = start[..., None, :] + vector[..., None, :] * np.linspace(0.05, 0.95, 10)[:, None]
        xx, yy = np.rint(pos).astype(int).transpose(3, 0, 1, 2)
        affinity = (
            maps[26 + k, yy, xx] * unit[:, :, 0, None] + maps[27 + k, yy, xx] * unit[:, :, 1, None]
        )
        scores = affinity.mean(-1)
        choices = np.argwhere(((affinity > 0.05).sum(-1) >= 6) & (scores > 0.05))
        used_a, used_b = set(), set()
        for i, j in sorted(choices, key=lambda ij: -scores[tuple(ij)]):
            if i in used_a or j in used_b:
                continue
            links = [g for g in groups if g.get(a) == i or g.get(b) == j]
            merged = {a: i, b: j}
            for group in links:
                if any(merged.get(t, v) != v for t, v in group.items()):
                    break
                merged.update(group)
            else:
                for group in links:
                    groups.remove(group)
                groups.append(merged)
                used_a.add(i)
                used_b.add(j)
    # Foot-only clusters frequently duplicate the other ankle in BODY_25.
    return [
        {int(t): peaks[t][i] for t, i in g.items()}
        for g in groups
        if sum(t < 19 for t in g) >= (5 if max(g) >= 19 else 3)
    ]


def detection(points, width, height):
    """Convert unpadded pixel keypoints into a clipped, half-open rectangle."""
    valid = {
        k: v for k, v in points.items() if v[2] > 0 and 0 <= v[0] < width and 0 <= v[1] < height
    }
    if len(valid) < 3:
        return None
    x, y, w, h = cv2.boundingRect(np.float32([v[:2] for v in valid.values()]))
    if w < 2 or h < 2:
        return None
    return dict(box=[x, y, x + w, y + h], points=valid)


class Pose:
    def __init__(self, models, device, height=368, face=False):
        if height < 64 or height % 16:
            raise ValueError("Pose height must be a multiple of 16 and >=64")
        self.height = height
        self.body = OpenPoseNet(
            Path(models) / "pose/body_25", "pose_iter_584000.caffemodel", device
        )
        self.face = (
            OpenPoseNet(Path(models) / "face", "pose_iter_116000.caffemodel", device)
            if face
            else None
        )

    def __call__(self, frame):
        h, w = frame.shape[:2]
        scale = self.height / h
        width = max(1, round(w * scale))
        bgr = cv2.resize(frame, (width, self.height))
        bgr = cv2.copyMakeBorder(
            bgr, 0, 0, 0, -width % 16, cv2.BORDER_CONSTANT, value=(128, 128, 128)
        )
        people = []
        for group in decode(self.body(bgr)):
            points = {
                t: ((x + 0.5) * 8 / scale, (y + 0.5) * 8 / scale, s)
                for t, (x, y, s) in group.items()
            }
            person = detection(points, w, h)
            if person:
                if self.face:
                    person["face"] = self.landmarks(frame, person)
                people.append(person)
        return people

    def landmarks(self, frame, person):
        pts = person["points"]
        head = [pts[t][:2] for t in (0, 15, 16, 17, 18) if t in pts]
        if not head:
            return []
        center = np.mean(head, axis=0)
        radius = max(10, np.ptp(head, axis=0).max() * 1.15)
        if 1 in pts:
            radius = max(radius, np.linalg.norm(center - pts[1][:2]))
        left, top = np.maximum(0, center - radius).astype(int)
        right, bottom = (center + radius).astype(int)
        crop = frame[top:bottom, left:right]
        maps = self.face(cv2.resize(crop, (368, 368)))[:70]
        result = []
        for m in maps:
            _, score, _, (x, y) = cv2.minMaxLoc(m)
            if score > 0.1:
                result.append(
                    [
                        int(left + (x + 0.5) * crop.shape[1] / m.shape[1]),
                        int(top + (y + 0.5) * crop.shape[0] / m.shape[0]),
                    ]
                )
        return result
