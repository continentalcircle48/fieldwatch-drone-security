import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.pipeline.aerial_detector import VisDroneDetector, canonical_detections


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Array:
    def tolist(self):
        return [1, 2, 3, 4]


class AerialDetectorTests(unittest.TestCase):
    def test_class_mapping_and_unscored_categories(self):
        boxes = [SimpleNamespace(cls=Scalar(index), conf=Scalar(0.9), xyxy=[Array()]) for index in range(4)]
        result = SimpleNamespace(names={0: "pedestrian", 1: "people", 2: "van", 3: "motor"}, boxes=boxes)
        detections = canonical_detections(result)
        self.assertEqual([item["object_type"] for item in detections], ["person", "person", "motorcycle"])
        self.assertTrue(all(item["track_id"] is None for item in detections))

    def test_unrecognized_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "untrusted.pt"
            path.write_bytes(b"not the pinned checkpoint")
            with self.assertRaises(ValueError):
                VisDroneDetector(path)


if __name__ == "__main__":
    unittest.main()