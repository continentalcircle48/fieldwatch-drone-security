import tempfile
import unittest
from pathlib import Path

import cv2
import motmetrics as mm
import numpy as np

from backend.visdrone_tracking import compare_sequence, summarize, tracker_inputs, tracking_frame
from backend.evaluate import sha256_file
from backend.store.index import FrameIndex
from backend.visdrone_pipeline_eval import evaluate_pipeline


def labeled(track_id, object_type="car", score=1):
    return {"track_id": track_id, "object_type": object_type, "score": score, "box": [0, 0, 10, 10]}


def tracked(track_id, object_type="car"):
    return {"track_id": track_id, "object_type": object_type, "box": [0, 0, 10, 10]}


class TrackingEvaluationTests(unittest.TestCase):
    def test_identity_switch_and_fragmentation(self):
        accumulator = mm.MOTAccumulator(auto_id=True)
        tracking_frame(accumulator, [labeled(0)], [tracked(4)])
        tracking_frame(accumulator, [labeled(0)], [])
        tracking_frame(accumulator, [labeled(0)], [tracked(5)])
        result = summarize(accumulator)
        self.assertEqual(result["num_switches"], 1)
        self.assertEqual(result["num_fragmentations"], 1)
        self.assertEqual(result["num_misses"], 1)
        self.assertIsNotNone(result["idf1"])

    def test_wrong_class_cannot_match(self):
        accumulator = mm.MOTAccumulator(auto_id=True)
        tracking_frame(accumulator, [labeled(1, "person")], [tracked(2, "car")])
        result = summarize(accumulator)
        self.assertEqual((result["num_misses"], result["num_false_positives"]), (1, 1))

    def test_ignored_regions_do_not_count_as_false_positive(self):
        accumulator = mm.MOTAccumulator(auto_id=True)
        ignored = tracking_frame(accumulator, [labeled(0, None, 0)], [tracked(1)])
        self.assertEqual(ignored, 1)
        self.assertEqual(summarize(accumulator)["num_false_positives"], 0)

    def test_tracker_receives_numpy_backed_detection_boxes(self):
        boxes = tracker_inputs([{"object_type": "car", "confidence": 0.8, "box": [1, 2, 11, 12]}], (100, 100))
        self.assertEqual(boxes.data.shape, (1, 6))
        self.assertEqual(int(boxes.cls[0]), 2)
        self.assertEqual(tracker_inputs([], (100, 100)).data.shape, (0, 6))

    def test_comparison_shares_one_raw_detection_set_per_original_frame(self):
        class FakeDetector:
            calls = 0

            def detect_raw(self, image):
                self.calls += 1
                return [{"object_type": "car", "confidence": 0.9, "box": [10, 10, 30, 30], "track_id": None}]

        class FakeTracker:
            def __init__(self):
                self.inputs = []

            def update(self, boxes, image):
                self.inputs.append(boxes.data.copy())
                return np.array([[10, 10, 30, 30, 1, 0.9, 2, 0]])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence = root / "sequences" / "test"
            sequence.mkdir(parents=True)
            (root / "annotations").mkdir()
            for number in (1, 2):
                self.assertTrue(cv2.imwrite(str(sequence / f"{number:07d}.jpg"), np.zeros((100, 100, 3), dtype=np.uint8)))
            (root / "annotations" / "test.txt").write_text("1,0,10,10,20,20,1,4,0,0\n2,0,10,10,20,20,1,4,0,0\n", encoding="utf-8")
            detector = FakeDetector()
            first = FakeTracker()
            second = FakeTracker()
            result = compare_sequence(root, "test", detector, {"first": first, "second": second}, frame_limit=2, image_size=100)
        self.assertEqual(detector.calls, 2)
        self.assertEqual([frame["frame_number"] for frame in result["frames"]], [1, 2])
        self.assertEqual(result["tracker_metrics"]["first"]["num_matches"], 2)
        self.assertEqual(result["raw_detection_metrics"]["car"]["true_positive"], 2)
        self.assertEqual(result["raw_detection_metrics"]["car"]["recall"], 1)
        for first_input, second_input in zip(first.inputs, second.inputs):
            np.testing.assert_array_equal(first_input, second_input)

    def test_pipeline_evaluation_validates_video_and_frame_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence = root / "sequences" / "test"
            sequence.mkdir(parents=True)
            (root / "annotations").mkdir()
            source_frame = sequence / "0000001.jpg"
            source_frame.write_bytes(b"original image")
            (root / "annotations" / "test.txt").write_text("1,0,10,10,20,20,1,4,0,0\n", encoding="utf-8")
            video = root / "video.mp4"
            video.write_bytes(b"encoded video")
            database = root / "analysis.db"
            index = FrameIndex(database)
            index.connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", ("test", str(video), 30, "2026-01-01T00:00:00+00:00"))
            frame_id = index.add_frame("test", 0, 0, "2026-01-01T00:00:00+00:00")
            index.add_detections(frame_id, [("car", 1, 0.9, 10, 10, 30, 30, None, 1)])
            index.close()
            mapping = {"sequence": "test", "frame_count": 1, "assumed_fps": 30, "video_sha256": sha256_file(video),
                       "frames": [{"video_frame": 0, "source_frame": 1, "source_file": "0000001.jpg", "sha256": sha256_file(source_frame)}]}
            report = evaluate_pipeline(database, "test", root, mapping)
            self.assertEqual(report["tracker_metrics"]["num_matches"], 1)
            self.assertEqual(report["frame_count"], 1)
            for invalid in ([], {**mapping, "sequence": ".."}, {**mapping, "frames": [None]}):
                with self.assertRaises(ValueError):
                    evaluate_pipeline(database, "test", root, invalid)
            video.write_bytes(b"different video")
            with self.assertRaises(ValueError):
                evaluate_pipeline(database, "test", root, mapping)


if __name__ == "__main__":
    unittest.main()