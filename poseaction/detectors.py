"""Optional native OpenPose and YOLOv3 comparison backends."""

import re
from pathlib import Path

import cv2
import numpy as np

from .pose import detection


def ava_labels(path):
    text = Path(path).read_text()
    pairs = re.findall(r'name:\s*"([^"]+)"\s+label_id:\s*(\d+)', text)
    labels = {int(i): name for name, i in pairs}
    if set(labels) != set(range(1, 81)):
        raise ValueError("Expected the full AVA v2.2 label map, IDs 1–80")
    return [labels[i] for i in range(1, 81)]


class Native:
    def __init__(self, models, device, height, face):
        try:
            from openpose import pyopenpose as op
        except ImportError:
            import pyopenpose as op
        self.op = op
        self.face = face
        self.wrapper = op.WrapperPython()
        self.wrapper.configure(
            dict(
                model_folder=str(Path(models).resolve()) + "/",
                model_pose="BODY_25",
                net_resolution=f"-1x{height}",
                face=face,
                render_pose=0,
                num_gpu=0 if device == "cpu" else 1,
            )
        )
        self.wrapper.start()

    def __call__(self, frame):
        datum = self.op.Datum()
        datum.cvInputData = frame
        if not self.wrapper.emplaceAndPop(self.op.VectorDatum([datum])):
            raise RuntimeError("OpenPose failed to process frame")
        people = []
        if datum.poseKeypoints is None:
            return people
        for i, body in enumerate(datum.poseKeypoints):
            p = detection(dict(enumerate(body.tolist())), frame.shape[1], frame.shape[0])
            if p:
                if self.face and datum.faceKeypoints is not None:
                    p["face"] = [[int(x), int(y)] for x, y, s in datum.faceKeypoints[i] if s > 0.1]
                people.append(p)
        return people


class Yolo:
    def __init__(self, cfg, weights):
        net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
        self.detector = cv2.dnn_DetectionModel(net)
        self.detector.setInputParams(size=(608, 608), scale=1 / 255, swapRB=True)

    def detect(self, frame):
        h, w = frame.shape[:2]
        ids, conf, boxes = self.detector.detect(frame, confThreshold=0.25, nmsThreshold=0.45)
        people, objects = [], []
        for i in np.argsort(-np.asarray(conf).flatten()):
            x, y, bw, bh = map(int, boxes[i])
            rect = [max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)]
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue
            if ids[i] == 0:
                people.append(dict(box=rect, points={}))
            elif len(objects) < 5:
                objects.append(np.array(rect) / [w, h, w, h])
        return people, objects

    def __call__(self, frame):
        return self.detect(frame)[0]
