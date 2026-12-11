import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.visdrone_video import convert_sequence
from backend.evaluate import sha256_file


class SequenceVideoTests(unittest.TestCase):
    def test_one_based_source_mapping_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sequence"
            source.mkdir()
            for number in range(1, 4):
                self.assertTrue(cv2.imwrite(str(source / f"{number:07d}.jpg"), np.full((100, 120, 3), number * 30, dtype=np.uint8)))
            output = root / "video.mp4"
            report = root / "mapping.json"
            result = convert_sequence(source, output, report, 3, 10)
            self.assertEqual([(item["video_frame"], item["source_frame"]) for item in result["frames"]], [(0, 1), (1, 2), (2, 3)])
            self.assertEqual(result["video_sha256"], sha256_file(output))
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["assumed_fps"], 10)
            with self.assertRaises(ValueError):
                convert_sequence(source, output, report, 3, 10)

    def test_missing_frame_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                convert_sequence(root, root / "video.mp4", root / "report.json", 1, 30)
            self.assertFalse((root / "video.mp4").exists())
            self.assertFalse((root / "report.json").exists())


if __name__ == "__main__":
    unittest.main()