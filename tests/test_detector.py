import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.pipeline.detector import YoloDetector


class DetectorTests(unittest.TestCase):
    def test_tracking_uses_requested_coco_classes(self):
        class FakeModel:
            def track(self, image, **kwargs):
                self.options = kwargs
                return [SimpleNamespace(boxes=[])]

        model = FakeModel()
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda weights: model)}):
            detector = YoloDetector(image_size=1280, confidence=0.1)
            self.assertEqual(detector.detect(object()), [])
        self.assertEqual(model.options["classes"], [0, 2, 3, 5, 7])
        self.assertTrue(model.options["persist"])
        self.assertEqual(model.options["imgsz"], 1280)
        self.assertEqual(model.options["conf"], 0.1)

    def test_invalid_image_size_is_rejected(self):
        for size in (0, -32, 641):
            with self.assertRaises(ValueError):
                YoloDetector(image_size=size)

    def test_invalid_confidence_is_rejected(self):
        for value in (0, -0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                YoloDetector(confidence=value)

    def test_raw_detection_does_not_run_tracker(self):
        class FakeModel:
            def predict(self, image, **kwargs):
                self.options = kwargs
                return [SimpleNamespace(boxes=[])]

            def track(self, image, **kwargs):
                raise AssertionError("Raw detection must not invoke tracking")

        model = FakeModel()
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda weights: model)}):
            detector = YoloDetector(image_size=1280, confidence=0.1)
            self.assertEqual(detector.detect_raw(object()), [])
        self.assertEqual(model.options["conf"], 0.1)
        self.assertEqual(model.options["imgsz"], 1280)
        self.assertEqual(model.options["classes"], [0, 2, 3, 5, 7])


if __name__ == "__main__":
    unittest.main()