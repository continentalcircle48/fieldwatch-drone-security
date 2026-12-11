import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backend.pipeline.tiled_detector import TiledYoloDetector


class TiledDetectorTests(unittest.TestCase):
    def test_sliced_inference_options_and_class_filtering(self):
        arguments = {}

        class FakeModel:
            @staticmethod
            def from_pretrained(**kwargs):
                arguments["model"] = kwargs
                return object()

        def fake_predict(image, model, **kwargs):
            arguments["pixel"] = image[0, 0].tolist()
            arguments["slicing"] = kwargs
            box = SimpleNamespace(to_xyxy=lambda: [10, 20, 30, 40])
            return SimpleNamespace(object_prediction_list=[
                SimpleNamespace(category=SimpleNamespace(name="car"), score=SimpleNamespace(value=0.8), bbox=box),
                SimpleNamespace(category=SimpleNamespace(name="chair"), score=SimpleNamespace(value=0.9), bbox=box)])

        with patch.dict(sys.modules, {"sahi": SimpleNamespace(AutoDetectionModel=FakeModel),
                                     "sahi.predict": SimpleNamespace(get_sliced_prediction=fake_predict)}):
            detector = TiledYoloDetector("model.pt", image_size=1280, tile_size=640, overlap=0.2)
            results = detector.detect_raw(np.array([[[1, 2, 3]]], dtype=np.uint8))
        self.assertEqual(arguments["pixel"], [3, 2, 1])
        self.assertEqual(arguments["slicing"]["postprocess_type"], "NMS")
        self.assertFalse(arguments["slicing"]["postprocess_class_agnostic"])
        self.assertFalse(arguments["slicing"]["perform_standard_pred"])
        self.assertEqual(arguments["slicing"]["slice_width"], 640)
        self.assertEqual(results, [{"object_type": "car", "track_id": None, "confidence": 0.8, "box": [10, 20, 30, 40]}])

    def test_invalid_options_are_rejected(self):
        for kwargs in ({"confidence": 0}, {"overlap": 1}, {"tile_size": 0}, {"image_size": 641}):
            with self.assertRaises(ValueError):
                TiledYoloDetector("model.pt", **kwargs)


if __name__ == "__main__":
    unittest.main()