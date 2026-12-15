"""AlphAction interface. Frame input is BGR, boxes are normalized XYXY."""

import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import PROFILES
from .bootstrap import REV, VENDOR


def configure(profile, ava=False):
    marker = VENDOR / "revision"
    if not marker.exists() or marker.read_text() != REV:
        raise RuntimeError("Run python -m poseaction.bootstrap PATH_TO_ALPHACTION first")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from alphaction.config import cfg

    c = cfg.clone()
    c.merge_from_file(str(VENDOR / "config_files" / (profile + ".yaml")))
    if not ava:
        head = c.MODEL.ROI_ACTION_HEAD
        head.NUM_CLASSES = head.NUM_PERSON_MOVEMENT_CLASSES = 12
        head.NUM_OBJECT_MANIPULATION_CLASSES = head.NUM_PERSON_INTERACTION_CLASSES = 0
        head.OBJECT_LOSS_WEIGHT = head.PERSON_LOSS_WEIGHT = 0.0
        head.POSE_LOSS_WEIGHT = 1.2
        s = c.SOLVER
        s.BASE_LR, s.STEPS, s.MAX_ITER = 0.000125, (560000, 720000), 100000
        s.VIDEOS_PER_BATCH = c.TEST.VIDEOS_PER_BATCH = 2
    return c


def load_weights(model, path, backbone=False):
    from alphaction.structures.memory_pool import MemoryPool

    # Intermediate training snapshots also serialize an (unused) feature cache.
    # Permit just its pinned container and mapping types, never unrestricted pickle.
    with torch.serialization.safe_globals([MemoryPool, defaultdict, dict]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in ckpt.get("model", ckpt).items()}
    if backbone:
        model.backbone.load_state_dict(
            {k[9:]: v for k, v in state.items() if k.startswith("backbone.")}
        )
    else:
        model.load_state_dict(state)


def inputs(frames, boxes, cfg, device, train=False, *, demo_pixels=False):
    """Preprocess a clip using the pinned training transforms and padding."""
    from alphaction.dataset.transforms import build_transforms
    from alphaction.structures.bounding_box import BoxList

    h, w = frames[0].shape[:2]
    coords = np.asarray(boxes, np.float32).reshape(-1, 4)
    if demo_pixels:
        # The historical demo passed cv2.boundingRect endpoints straight to
        # BoxList. Its inclusive convention differs by one pixel from NTU.
        proposals = BoxList(coords.copy(), (w, h)).clip_to_image(remove_empty=False)
    else:
        coords = coords * [w, h, w, h]
        coords[:, 2:] -= 1
        proposals = BoxList(coords, (w, h))
    rgb = np.ascontiguousarray(np.asarray(frames)[..., ::-1])
    pathways, boxes, _ = build_transforms(cfg, train)(rgb, proposals)
    pad_w, pad_h = (-d % 16 for d in boxes.size)
    slow, fast = (F.pad(t, (0, pad_w, 0, pad_h)).to(device) for t in pathways)
    return slow, fast, boxes.to(device)


class Action:
    def __init__(self, profile, weights, device, *, backbone=False, ava=False):
        self.cfg = configure(profile, ava)
        from alphaction.modeling.detector import build_detection_model

        self.model = build_detection_model(self.cfg)
        # In-place dropout mutates the ReLU output saved for the backward pass.
        self.model.roi_heads.action.predictor.dropout.inplace = False
        load_weights(self.model, weights, backbone)
        self.model.to(device).eval()
        self.device = device
        self.memory = defaultdict(dict)

    def batch(self, samples):
        from alphaction.structures.bounding_box import BoxList

        slow, fast, boxes = zip(*samples, strict=True)
        empty = [BoxList(b.bbox.new_empty(0, 4), b.size) for b in boxes]
        return torch.stack(slow), torch.stack(fast), boxes, empty

    @torch.inference_mode()
    def predict(self, samples, second=None, objects=None):
        """Independent clips by default; optional causal memory for one stream."""
        slow, fast, boxes, empty = self.batch(samples)
        objects = empty if objects is None else objects
        extras = dict(
            movie_ids=list(range(len(boxes))),
            timestamps=[0] * len(boxes),
            person_pool=defaultdict(dict),
        )
        if second is None or not self.cfg.MODEL.IA_STRUCTURE.ACTIVE:
            results = self.model(slow, fast, boxes, objects, extras)
        else:
            if len(boxes) != 1:
                raise ValueError("One stream per Action instance")
            p, o = self.model(slow, fast, boxes, objects, part_forward=0)
            history = self.memory[0]
            for t in list(history):
                if t < second - self.cfg.MODEL.IA_STRUCTURE.LENGTH[0]:
                    del history[t]
            extras.update(
                timestamps=[second], person_pool=self.memory, current_feat_p=p, current_feat_o=o
            )
            results = self.model(None, None, boxes, objects, extras, part_forward=1)
            history[second] = p[0]
        return [b.get_field("scores").cpu().numpy() for b in results]

    def window(self, frames, boxes, second, objects=None):
        # Keep centered 64-frame windows intact; resample shorter causal windows.
        indices = np.linspace(0, len(frames) - 1, 64).round().astype(int)
        h, w = frames[0].shape[:2]
        scale = min(256 / min(w, h), 464 / max(w, h))
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        resized = [cv2.resize(frame, size) for frame in frames]
        sample = inputs([resized[j] for j in indices], boxes, self.cfg, self.device)
        if objects is not None:
            from alphaction.structures.bounding_box import BoxList

            ow, oh = sample[2].size
            coords = np.array(objects, dtype=np.float32).reshape(-1, 4) * [ow, oh, ow, oh]
            objects = [BoxList(coords, (ow, oh)).to(self.device)]
        return self.predict([sample], second, objects)[0]

    def demo_window(self, frames, pixel_boxes):
        """Original single-resize demo path for a complete 64-frame baseline clip."""
        sample = inputs(frames, pixel_boxes, self.cfg, self.device, demo_pixels=True)
        return self.predict([sample])[0]
