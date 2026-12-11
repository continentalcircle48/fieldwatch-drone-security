import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from backend.export_video import HEADER_HEIGHT, export_video, format_timestamp, render_frame, validate_encoded_video
from backend.store.index import FrameIndex


class RenderTests(unittest.TestCase):
    def test_exact_frame_box_id_and_alert_are_drawn_without_mutating_source(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        frame = {"frame_number": 12, "timestamp_ms": 1234}
        detections = [{"x1": 100, "y1": 90, "x2": 180, "y2": 150, "object_type": "car",
                       "entity_id": 7, "track_id": 5, "confidence": 0.85}]
        with patch("backend.export_video.cv2.putText", wraps=__import__("cv2").putText) as put_text:
            rendered = render_frame(image, frame, detections, [{"message": "Possible loitering"}])
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("car E7 0.85", labels)
        self.assertTrue(any("ALERT: Possible loitering" in label for label in labels))
        self.assertTrue(any("00:01.234" in label for label in labels))
        self.assertEqual(rendered.shape, (180 + HEADER_HEIGHT, 320, 3))
        self.assertTrue(rendered[HEADER_HEIGHT + 150, 100].any())
        self.assertFalse(image.any())

    def test_track_fallback_and_empty_alerts(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        detection = {"x1": 10, "y1": 10, "x2": 80, "y2": 60, "object_type": "person",
                     "entity_id": None, "track_id": 3, "confidence": 0.9}
        with patch("backend.export_video.cv2.putText", wraps=__import__("cv2").putText) as put_text:
            render_frame(image, {"frame_number": 0, "timestamp_ms": 0}, [detection], [])
        self.assertIn("person T3 0.90", [call.args[1] for call in put_text.call_args_list])
        self.assertEqual(format_timestamp(61001), "01:01.001")


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.video = self.root / "source.mp4"
        self.database = self.root / "analysis.db"
        self.output = self.root / "annotated.mp4"
        self.report = self.root / "report.json"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
        self.assertTrue(writer.isOpened())
        for number in range(12):
            writer.write(np.full((180, 320, 3), number * 15, dtype=np.uint8))
        writer.release()
        index = FrameIndex(self.database)
        index.connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", ("test", str(self.video), 10.0, "2026-01-01T00:00:00+00:00"))
        ids = []
        for number in range(12):
            ids.append(index.add_frame("test", number, number * 100, "2026-01-01T00:00:00+00:00"))
        index.add_detections(ids[0], [("car", 4, 0.9, 50, 80, 120, 120, "Gate", 7)])
        index.add_detections(ids[8], [])
        index.connection.execute("INSERT INTO alerts (frame_id, type, severity, zone, track_id, first_seen_ms, message, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                 (ids[0], "test_alert", "high", "Gate", 4, 0, "Review this observation", 7))
        index.connection.commit()
        index.close()

    def test_export_preserves_timing_matched_boxes_and_blank_gaps(self):
        original_hash = hashlib.sha256(self.database.read_bytes()).hexdigest()
        result = export_video(self.database, "test", self.output, self.report, max_width=320, max_hold_ms=500)
        self.assertEqual((result["indexed_frames"], result["analyzed_frames"], result["output_frames"]), (12, 2, 12))
        self.assertEqual(result["detections_by_class"], {"car": 1})
        self.assertEqual(result["alerts"][0]["frame_number"], 0)
        self.assertEqual(json.loads(self.report.read_text(encoding="utf-8"))["alert_count"], 1)
        self.assertEqual(hashlib.sha256(self.database.read_bytes()).hexdigest(), original_hash)
        capture = cv2.VideoCapture(str(self.output))
        self.assertTrue(capture.isOpened())
        self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 12)
        self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 10, places=1)
        decoded = []
        while True:
            success, image = capture.read()
            if not success:
                break
            decoded.append(image)
        capture.release()
        self.assertEqual(len(decoded), 12)
        self.assertGreater(int(decoded[0][HEADER_HEIGHT + 100, 50, 1]), 70)
        self.assertLess(float(decoded[0][HEADER_HEIGHT + 160, 280].mean()), 10)
        self.assertLess(float(decoded[4][HEADER_HEIGHT + 160, 280].mean()), 10)
        self.assertLess(float(decoded[6][HEADER_HEIGHT + 160, 280].mean()), 10)
        self.assertGreater(float(decoded[8][HEADER_HEIGHT + 160, 280].mean()), 90)

    def test_existing_output_is_not_overwritten(self):
        self.output.write_bytes(b"existing video")
        with self.assertRaises(ValueError):
            export_video(self.database, "test", self.output, self.report)
        self.assertEqual(self.output.read_bytes(), b"existing video")
        self.assertFalse(self.report.exists())

    def test_mismatched_index_fails_without_outputs(self):
        index = FrameIndex(self.database)
        index.add_frame("test", 12, 1200, "2026-01-01T00:00:01+00:00")
        index.close()
        with self.assertRaises(ValueError):
            export_video(self.database, "test", self.output, self.report)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report.exists())

    def test_bad_encoded_output_is_rejected(self):
        self.output.write_bytes(b"not a video")
        with self.assertRaises(ValueError):
            validate_encoded_video(self.output, 12, 10, (320, 264))


if __name__ == "__main__":
    unittest.main()