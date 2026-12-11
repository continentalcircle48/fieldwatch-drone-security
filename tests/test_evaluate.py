import tempfile
import unittest
from pathlib import Path

from backend.evaluate import box_iou, evaluate_frame, evaluate_run, sha256_file
from backend.store.index import FrameIndex


class EvaluationTests(unittest.TestCase):
    def test_intersection_over_union(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0)

    def test_duplicate_and_wrong_class_are_false_positives(self):
        labels = [{"object_type": "car", "box": [0, 0, 10, 10]},
                  {"object_type": "person", "box": [20, 20, 30, 30]}]
        predictions = [{"object_type": "car", "box": [0, 0, 10, 10], "confidence": 0.9},
                       {"object_type": "car", "box": [0, 0, 10, 10], "confidence": 0.8},
                       {"object_type": "truck", "box": [20, 20, 30, 30], "confidence": 0.7}]
        result = evaluate_frame(labels, predictions)
        self.assertEqual(result["car"], {"true_positive": 1, "false_positive": 1, "false_negative": 0})
        self.assertEqual(result["person"], {"true_positive": 0, "false_positive": 0, "false_negative": 1})
        self.assertEqual(result["truck"], {"true_positive": 0, "false_positive": 1, "false_negative": 0})

    def test_empty_predictions_and_iou_threshold(self):
        labels = [{"object_type": "car", "box": [0, 0, 10, 10]}]
        self.assertEqual(evaluate_frame(labels, [])["car"]["false_negative"], 1)
        prediction = [{"object_type": "car", "box": [5, 0, 15, 10], "confidence": 0.5}]
        self.assertEqual(evaluate_frame(labels, prediction, iou_threshold=0.5)["car"]["true_positive"], 0)
        self.assertEqual(evaluate_frame(labels, prediction, iou_threshold=0.3)["car"]["true_positive"], 1)

    def test_invalid_inputs_are_rejected(self):
        for box in ([0, 0, 0, 1], [0, 0, float("nan"), 1], [0, 0, 1]):
            with self.assertRaises(ValueError):
                box_iou(box, [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            evaluate_frame([], [], iou_threshold=0)
        with self.assertRaises(ValueError):
            evaluate_frame([], [{"object_type": "car", "box": [0, 0, 1, 1], "confidence": 1.1}])


class RunEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.source = root / "clip.mp4"
        self.source.write_bytes(b"video fixture")
        self.database = root / "analysis.db"
        index = FrameIndex(self.database)
        index.connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", ("test", str(self.source), 10, "2026-01-01T00:00:00+00:00"))
        frame_id = index.add_frame("test", 0, 0, "2026-01-01T00:00:00+00:00")
        index.add_frame("test", 1, 100, "2026-01-01T00:00:00+00:00")
        index.add_detections(frame_id, [("car", 1, 0.9, 0, 0, 10, 10, None, 1),
                                        ("truck", 2, 0.8, 20, 20, 30, 30, None, 2)])
        index.close()
        self.annotations = {"source_sha256": sha256_file(self.source), "annotation_status": "Fixture labels", "classes": ["car", "person"],
                            "frames": [{"frame_number": 0, "reviewed": True, "objects": [
                                {"object_type": "car", "box": [0, 0, 10, 10]},
                                {"object_type": "person", "box": [40, 40, 50, 50]}]}]}

    def test_scoped_run_scores_only_reviewed_classes(self):
        result = evaluate_run(self.database, "test", self.annotations)
        self.assertEqual(result["annotation_status"], "Fixture labels")
        self.assertEqual(result["by_class"]["car"]["precision"], 1)
        self.assertEqual(result["by_class"]["car"]["recall"], 1)
        self.assertEqual(result["by_class"]["person"]["recall"], 0)
        self.assertIsNone(result["by_class"]["person"]["precision"])
        self.assertNotIn("truck", result["by_class"])

    def test_refuses_unreviewed_mismatched_and_unanalyzed_frames(self):
        for changed in ([], {**self.annotations, "source_sha256": "wrong"},
                        {**self.annotations, "frames": [{"frame_number": 0, "reviewed": False, "objects": []}]},
                        {**self.annotations, "frames": [{"frame_number": 1, "reviewed": True, "objects": []}]},
                        {**self.annotations, "frames": self.annotations["frames"] * 2}):
            with self.assertRaises(ValueError):
                evaluate_run(self.database, "test", changed)

    def test_unknown_run_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_run(self.database, "other", self.annotations)


if __name__ == "__main__":
    unittest.main()