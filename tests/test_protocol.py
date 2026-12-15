import csv
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from poseaction import LABELS, PROFILES
from poseaction.action import configure
from poseaction.dataset import indices, prepare, split_records
from poseaction.demo import SavedBoxes, demo_pipeline
from poseaction.metrics import annotations, evaluate
from poseaction.ops import ROIAlign3d, SoftmaxFocalLoss
from poseaction.pose import decode, detection
from poseaction.video import Tracker, contexts, live_pipeline, process, rolling_pipeline, windows


class Protocol(unittest.TestCase):
    def test_rolling_does_not_block_or_queue_behind_slow_inference(self):
        started, release = threading.Event(), threading.Event()
        frame = np.zeros((24, 24, 3), np.uint8)
        action = Mock()

        def slow(frames, boxes, second, objects):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Preview blocked behind the worker")
            return np.eye(12)[: len(boxes)]

        def records():
            for i in range(120):
                # Only the midpoint of the first window has a subject.
                people = [{"id": 3, "box": [1, 1, 22, 22]}] if i == 32 else []
                yield i, frame, people

        action.window.side_effect = slow
        stream = rolling_pipeline(records(), 30, action, LABELS, 0.5)
        try:
            for _ in range(64):
                self.assertEqual(next(stream)[1], {})
            self.assertTrue(started.wait(3))
            for _ in range(20):
                self.assertEqual(next(stream)[1], {})
            release.set()
            for _, predictions in stream:
                if predictions:
                    self.assertEqual(predictions[3]["prediction_frame"], 32)
                    self.assertAlmostEqual(predictions[3]["prediction_second"], 64 / 30)
                    break
                time.sleep(0.005)
            else:
                self.fail("Worker result missing")
            action.window.assert_called_once()
        finally:
            release.set()
            stream.close()

    def test_preview_only_uses_no_output_files(self):
        cap = Mock()
        cap.get.return_value = 30
        cap.read.return_value = True, np.zeros((24, 24, 3), np.uint8)
        with (
            patch.object(cv2, "VideoCapture", return_value=cap),
            patch.object(cv2, "VideoWriter") as writer,
            patch.object(cv2, "currentUIFramework", return_value="test", create=True),
            patch.object(cv2, "imshow") as preview,
            patch.object(cv2, "waitKey", return_value=27),
            patch.object(cv2, "destroyAllWindows"),
            patch.object(Path, "open") as files,
            patch("tempfile.TemporaryFile") as cache,
        ):
            process("stream", None, lambda f: [], Mock(), LABELS, live=True, preview=True, limit=2)
            preview.assert_called_once()
            cap.release.assert_called_once()
            writer.assert_not_called()
            cache.assert_not_called()
            files.assert_not_called()

    def test_demo_uses_complete_clips_and_expires_labels_after_dropout(self):
        person = {"box": [5, 4, 18, 20], "id": 0}
        records = ((i, i, [] if i == 39 else [person]) for i in range(80))
        action = Mock()
        action.demo_window.side_effect = [np.array([[0.2, 0.8]]), np.array([[0.51, 0.49]])]
        output = list(demo_pipeline(records, 25, action, LABELS, 0.6))
        self.assertEqual([i for batch, _ in output for i, _, _ in batch], list(range(80)))
        self.assertEqual(
            [c.args[0] for c in action.demo_window.call_args_list],
            [list(range(64)), list(range(14, 78))],
        )
        results = [r for batch, r in output for _ in batch]
        self.assertEqual(
            [i for i, r in enumerate(results) if 0 in r], [*range(32, 39), *range(46, 53)]
        )
        self.assertEqual(results[38][0]["prediction_frame"], 32)
        self.assertEqual(results[38][0]["label"], "staggering")
        self.assertNotIn("label", results[46][0])
        self.assertEqual(results[46][0]["scores"], [0.51, 0.49])

    def test_saved_boxes_validate_frame_indices_and_pixel_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boxes.json"
            path.write_text('{"1": null}')
            with self.assertRaises(ValueError):
                SavedBoxes(path)
            path.write_text(json.dumps({"0": None, "1": [[0, 1, 40, 30], [2, 4, 12, 14]]}))
            boxes = SavedBoxes(path)
            self.assertEqual(boxes.people(0, (30, 40)), [])
            self.assertEqual([p["slot"] for p in boxes.people(1, (30, 40))], [1, 2])
            with self.assertRaises(ValueError):
                boxes.people(1, (30, 39))
            with self.assertRaises(ValueError):
                boxes.people(2, (30, 40))

    def test_preparation_uses_timestamp_one_not_geometric_midpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "S001C001P001R001A043.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
            for i in range(75):
                writer.write(np.full((48, 64, 3), i * 3, np.uint8))
            writer.release()
            pose = Mock(return_value=[{"box": [64, 36, 320, 180]}])
            prepare(root, root / "prepared", pose, 2)
            self.assertAlmostEqual(pose.call_args.args[0].mean(), 75, delta=2)
            data = annotations(root / "prepared/train.csv")
            self.assertEqual(data[(video.stem, 1)], ((0.1, 0.1, 0.5, 0.5), 3))

    def test_live_predictions_only_follow_completed_windows(self):
        action = Mock()
        action.window.return_value = np.eye(12)[:1]
        frame = np.zeros((24, 24, 3), np.uint8)
        records = [(i, frame, [{"id": 1, "box": [1, 1, 22, 22]}]) for i in range(10)]
        live = list(live_pipeline(records, 5, action, LABELS, 0))
        self.assertEqual(len(live), 10)
        self.assertTrue(all(not results for _, results in live[:5]))
        self.assertEqual(live[-1][1][1]["prediction_second"], 1)
        self.assertEqual(action.window.call_count, 2)

    def test_subject_split_keeps_views_and_actions_together(self):
        groups = {
            cls: [(f"S001C00{c}P00{p}R001A0{cls}", None) for p in range(1, 6) for c in (1, 2, 3)]
            for cls in (41, 42)
        }
        train, val = split_records(groups, 2, "subject")
        self.assertEqual((len(train), len(val)), (24, 6))
        self.assertTrue({n[8:12] for n, _ in train}.isdisjoint(n[8:12] for n, _ in val))

    def test_duration_and_alignment(self):
        np.testing.assert_array_equal(indices(25, 25), [0] * 25 + list(range(25)) + [24] * 25)
        np.testing.assert_array_equal(indices(50, 25), list(range(50)) + [49] * 25)
        np.testing.assert_array_equal(indices(80, 25), range(80))
        self.assertEqual(len(indices(42, 30)), 75)

    def test_legacy_fall_and_chest_pain(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text(
                "S001C001P001R001A043,1,0,0,1,1,5,0\nS001C001P001R001A045,1,0,0,1,1,5,0\n"
            )
            self.assertEqual([v[1] for v in annotations(path).values()], [3, 5])
            path.write_text("S001C001P001R001A043,1,0,0,1,1,4,0\n")
            with self.assertRaises(ValueError):
                annotations(path)

    def test_iou_duplicate_and_missed_detections(self):
        truth = {(name, 1): ((0, 0, 1, 1), 1) for name in "abc"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(
                    [
                        ["c", 1, 0, 0, 0.49, 1, 1, 0.99],
                        ["a", 1, 0, 0, 0.5, 1, 1, 0.9],
                        ["a", 1, 0, 0, 1, 1, 1, 0.8],
                        ["b", 1, 0, 0, 1, 1, 1, 0.7],
                    ]
                )
            stats = evaluate(truth, path)
            self.assertEqual(stats["matched"], 2)
            self.assertAlmostEqual(stats["mAP"], 1 / 3)
            self.assertEqual(stats["confusion"][0][-1], 1)

    def test_two_people_and_border_peak(self):
        heat = np.zeros((78, 12, 12), np.float32)
        for x in (0, 6):
            for j, k in enumerate((1, 2, 3)):
                heat[k, 11, x + 2 * j] = 1
            heat[[40, 42], 11, x : x + 5] = 1
        groups = decode(heat)
        self.assertEqual(len(groups), 2)
        self.assertEqual({round(g[1][0]) for g in groups}, {0, 6})
        self.assertIsNone(detection({0: (1, 1, 0), 1: (4, 5, 1)}, 10, 10))

    def test_tracking_reordering_disappearance_and_reentry(self):
        tracker = Tracker(1)

        def person(x):
            return {"box": [x, 0, x + 15, 15]}

        tracker.update([person(0), person(20)], 0)
        self.assertEqual([p["id"] for p in tracker.update([person(19), person(1)], 1)], [1, 0])
        tracker.update([], 2)
        self.assertEqual(tracker.update([person(2)], 3)[0]["id"], 0)
        self.assertEqual(tracker.update([person(20)], 4)[0]["id"], 2)

    def test_clock_and_centered_padding(self):
        frames = [(i, i, []) for i in range(2997)]
        chunks = list(windows(frames, 29.97))
        self.assertEqual(chunks[-1][0], 100)
        chunks = list(contexts(frames[:77], 25, True))
        self.assertEqual([c[0] for c in chunks], [1, 2, 3, None])
        self.assertEqual(chunks[0][2][0], 0)
        self.assertEqual(chunks[1][2], list(range(5, 69)))
        self.assertEqual(chunks[2][2][-1], 76)

    def test_both_modes_save_empty_frames_and_partial_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.mp4"
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
            for i in range(13):
                writer.write(np.full((48, 64, 3), i * 10, np.uint8))
            writer.release()
            traces = []
            for mode in (False, True):
                out = src.with_name(f"{mode}.mp4")
                action = Mock()
                action.window.return_value = np.eye(12)[:1]
                detector = Mock(
                    side_effect=[[]] * 5 + [[dict(box=[1, 2, 20, 26], points={})] for _ in range(8)]
                )
                process(str(src), out, detector, action, LABELS, stream=mode)
                action.window.assert_called_once()
                traces.append(out.with_suffix(".jsonl").read_text())
                self.assertEqual(len(traces[-1].splitlines()), 13)
                self.assertIn("sneeze/cough", traces[-1])
            self.assertEqual(*traces)

    def test_operators_have_gradients(self):
        source = torch.arange(32, dtype=torch.float).reshape(1, 1, 2, 4, 4).requires_grad_()
        boxes = torch.tensor([[0.0, 0.0, 0.0, 3.0, 3.0]])
        pooled = ROIAlign3d((1, 1), 1.0)(source, boxes)
        self.assertTrue(torch.allclose(pooled.flatten(), torch.tensor([7.5, 23.5])))
        loss = SoftmaxFocalLoss(2, -1, "sum")(pooled.reshape(1, 2), torch.tensor([0]))
        loss.backward()
        self.assertGreater(source.grad.abs().sum(), 0.0)

    def test_cpu_interaction_model(self):
        cfg = configure(PROFILES[1])
        from alphaction.modeling.detector import build_detection_model
        from alphaction.structures.bounding_box import BoxList

        with torch.inference_mode():
            model = build_detection_model(cfg).eval()
            box = BoxList(torch.tensor([[8.0, 4, 40, 57]]), (64, 64))
            empty = BoxList(torch.empty(0, 4), (64, 64))
            extras = dict(movie_ids=[0], timestamps=[1], person_pool={0: {}})
            result = model(
                torch.zeros(1, 3, 4, 64, 64), torch.zeros(1, 3, 32, 64, 64), [box], [empty], extras
            )
            scores = result[0].get_field("scores")
            self.assertEqual(tuple(scores.shape), (1, 12))
            self.assertAlmostEqual(scores.sum().item(), 1.0, places=5)
