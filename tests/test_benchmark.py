import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from backend.benchmark import benchmark, main


class BenchmarkTests(unittest.TestCase):
    def test_counts_only_requested_interval_and_does_not_invent_accuracy(self):
        frames = [(number, number * 100, object()) for number in range(10)]

        class Detector:
            def detect(self, image):
                return [{"object_type": "person", "track_id": 1}, {"object_type": "car", "track_id": None}]

        result = benchmark(frames, Detector(), sample_ms=200, limit_ms=500)
        self.assertEqual((result["decoded_frames"], result["sampled_frames"]), (5, 3))
        self.assertEqual(result["detections_by_class"], {"person": 3, "car": 3})
        self.assertEqual(result["unique_track_ids_by_class"], {"person": 1})
        self.assertIsNone(result["false_positives"])
        self.assertIsNone(result["ground_truth_object_count"])

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            benchmark([], object())

    def test_completed_report_is_written_once(self):
        class Frames:
            def __init__(self, path):
                pass

            def __iter__(self):
                yield 0, 0, object()

            def close(self):
                pass

        class Detector:
            def __init__(self, weights, confidence, image_size):
                self.confidence = confidence

            def detect(self, image):
                return []

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            args = ["benchmark", "video.mp4", "--models", "test.pt", "--limit-seconds", "1", "--confidence", "0.1", "--output", str(output)]
            with patch("sys.argv", args), patch("backend.benchmark.VideoFrames", Frames), patch("backend.benchmark.YoloDetector", Detector):
                main()
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(report["results"][0]["sampled_frames"], 1)
                self.assertEqual(report["confidence"], 0.1)
                with self.assertRaises(SystemExit):
                    main()


if __name__ == "__main__":
    unittest.main()