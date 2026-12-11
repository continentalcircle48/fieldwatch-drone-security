import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.visdrone import evaluate_annotations, evaluate_det_images, read_annotations


class VisDroneTests(unittest.TestCase):
    def test_det_parsing_and_ignore_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("10,20,30,40,1,4,0,1\n100,100,50,50,0,0,0,0\n200,200,40,40,1,5,0,0\n", encoding="utf-8")
            records = read_annotations(path)
        self.assertEqual(records[0]["box"], [10, 20, 40, 60])
        self.assertEqual(records[0]["object_type"], "car")
        predictions = [{"object_type": "car", "confidence": 0.9, "box": [10, 20, 40, 60]},
                       {"object_type": "car", "confidence": 0.8, "box": [110, 110, 120, 120]},
                       {"object_type": "car", "confidence": 0.7, "box": [205, 205, 215, 215]},
                       {"object_type": "car", "confidence": 0.6, "box": [300, 300, 310, 310]}]
        self.assertEqual(evaluate_annotations(records, predictions, ["car"])["car"],
                         {"true_positive": 1, "false_positive": 1, "false_negative": 0, "ignored_predictions": 2})

    def test_mot_preserves_one_based_frame_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("102,7,38,66,71,88,1,4,1,0\n", encoding="utf-8")
            record = read_annotations(path, "mot")[0]
        self.assertEqual((record["frame_number"], record["track_id"], record["box"]), (102, 7, [38, 66, 109, 154]))
        self.assertEqual((record["truncation"], record["occlusion"]), (1, 0))

    def test_invalid_columns_and_frame_numbers_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("0,1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_annotations(path)
            path.write_text("0,7,38,66,71,88,1,4,0,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_annotations(path, "mot")

    def test_det_evaluation_uses_raw_predictions_and_paired_labels(self):
        class FakeDetector:
            def detect_raw(self, image):
                return [{"object_type": "car", "confidence": 0.9, "box": [10, 20, 40, 60], "track_id": None}]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            self.assertTrue(cv2.imwrite(str(root / "images" / "001.jpg"), np.zeros((100, 100, 3), dtype=np.uint8)))
            (root / "annotations" / "001.txt").write_text("10,20,30,40,1,4,0,0\n", encoding="utf-8")
            report = evaluate_det_images(root, FakeDetector(), count=1, image_size=100)
        self.assertEqual(report["by_class"]["car"]["true_positive"], 1)
        self.assertEqual(report["by_class"]["car"]["recall"], 1)
        self.assertEqual(report["object_widths_after_resize"]["car"]["median_resized_width_px"], 30)
        self.assertEqual(report["images"][0]["image"], "001.jpg")


if __name__ == "__main__":
    unittest.main()