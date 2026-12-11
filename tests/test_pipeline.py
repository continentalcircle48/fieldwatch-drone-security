import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from backend.pipeline.entities import find_zone
from backend.run_pipeline import main, process_video
from backend.store.index import FrameIndex


class Image:
    shape = (100, 100, 3)


class Frames:
    fps = 1
    frame_count = 3

    def __iter__(self):
        for number in range(3):
            yield number, number * 1000, Image()


class Detector:
    def detect(self, image):
        return [{"object_type": "person", "track_id": 7, "confidence": 0.9, "box": [10, 10, 20, 20]}]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.index = FrameIndex(":memory:")
        self.addCleanup(self.index.close)
        self.start = datetime.fromisoformat("2026-01-01T23:59:59+00:00")
        self.config = {"night_start_hour": 22, "night_end_hour": 6, "loiter_seconds": 2,
                       "max_observation_gap_seconds": 2, "low_battery_percent": 20}
        self.zones = {"Gate": [[0, 0], [1, 0], [1, 1], [0, 1]]}

    def test_pipeline_indexes_frames_and_links_alerts_to_evidence(self):
        count = process_video(self.index, "test", "test.mp4", Frames(), Detector(), self.start, self.zones, self.config)
        self.assertEqual(count, 3)
        self.assertEqual(len(self.index.search_frames("test", object_type="person")), 3)
        self.assertEqual(self.index.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0], 1)
        self.assertEqual(self.index.connection.execute("SELECT zone FROM detections").fetchone()[0], "Gate")
        alert = self.index.connection.execute("SELECT * FROM alerts").fetchone()
        self.assertEqual((alert["type"], alert["first_seen_ms"], alert["zone"]), ("possible_loitering", 0, "Gate"))
        self.assertEqual(self.index.search_frames("test")[-1]["scenario_time"], "2026-01-02T00:00:01+00:00")

    def test_failed_pipeline_rolls_back(self):
        class BadDetector:
            def detect(self, image):
                raise RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            process_video(self.index, "failed", "test.mp4", Frames(), BadDetector(), self.start, {}, self.config)
        self.assertEqual(self.index.search_frames("failed"), [])
        self.assertEqual(self.index.connection.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 0)

    def test_zone_uses_box_bottom_center(self):
        self.assertEqual(find_zone([10, 10, 20, 20], 100, 100, self.zones), "Gate")
        self.assertIsNone(find_zone([110, 10, 120, 20], 100, 100, self.zones))

    def test_unsampled_frames_remain_indexed_without_detections(self):
        process_video(self.index, "sampled", "test.mp4", Frames(), Detector(), self.start, self.zones, self.config, sample_ms=2000)
        frames = self.index.search_frames("sampled")
        self.assertEqual([frame["analyzed"] for frame in frames], [1, 0, 1])
        self.assertEqual(len(self.index.search_frames("sampled", object_type="person")), 2)

    def test_default_tracks_at_five_fps_and_logs_first_sighting_once(self):
        class FastFrames:
            fps = 10
            frame_count = 11

            def __iter__(self):
                for number in range(self.frame_count):
                    yield number, number * 100, Image()

        process_video(self.index, "fast", "test.mp4", FastFrames(), Detector(), self.start, self.zones, self.config)
        frames = self.index.search_frames("fast")
        self.assertEqual([frame["frame_number"] for frame in frames if frame["analyzed"]], [0, 2, 4, 6, 8, 10])
        self.assertEqual(self.index.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0], 1)

    def test_simulated_battery_scenario_can_trigger_alert(self):
        class LongerFrames:
            fps = 1
            frame_count = 10

            def __iter__(self):
                for number in range(self.frame_count):
                    yield number, number * 1000, Image()

        process_video(self.index, "battery", "test.mp4", LongerFrames(), Detector(), self.start, {}, self.config, battery_end=0)
        alert = self.index.connection.execute("SELECT * FROM alerts WHERE type = 'low_battery'").fetchone()
        self.assertIsNotNone(alert)
        self.assertIn("Simulated battery", alert["message"])
        self.assertEqual(self.index.connection.execute("SELECT source FROM telemetry LIMIT 1").fetchone()[0], "simulated")

    def test_invalid_battery_scenario_is_rejected(self):
        with self.assertRaises(ValueError):
            process_video(self.index, "battery", "test.mp4", Frames(), Detector(), self.start, {}, self.config, battery_end=-1)

    def test_zone_transitions_count_entries_but_not_first_sighting(self):
        class LongerFrames:
            fps = 1
            frame_count = 4

            def __iter__(self):
                for number in range(self.frame_count):
                    yield number, number * 1000, Image()

        class MovingDetector:
            def __init__(self):
                self.position = iter([60, 10, 60, 10])

            def detect(self, image):
                x = next(self.position)
                return [{"object_type": "person", "track_id": 7, "confidence": 0.9, "box": [x, 10, x + 10, 20]}]

        zones = {"Gate": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
        process_video(self.index, "zones", "test.mp4", LongerFrames(), MovingDetector(), self.start, zones, self.config)
        types = [row[0] for row in self.index.connection.execute("SELECT event_type FROM events ORDER BY id")]
        self.assertEqual(types, ["first_sighting", "zone_entry", "zone_exit", "zone_entry"])
        self.assertEqual(self.index.connection.execute("SELECT visit_count FROM entities").fetchone()[0], 2)

    def test_fragmented_track_preserves_entity_and_alert_evidence(self):
        class FragmentingDetector:
            def __init__(self):
                self.ids = iter([7, 8, 8])

            def detect(self, image):
                return [{"object_type": "person", "track_id": next(self.ids), "confidence": 0.9, "box": [10, 10, 20, 20]}]

        process_video(self.index, "fragment", "test.mp4", Frames(), FragmentingDetector(), self.start, self.zones, self.config)
        entity_ids = [row[0] for row in self.index.connection.execute("SELECT DISTINCT entity_id FROM detections")]
        self.assertEqual(entity_ids, [1])
        alert = self.index.connection.execute("SELECT * FROM alerts WHERE type = 'possible_loitering'").fetchone()
        self.assertEqual((alert["entity_id"], alert["track_id"], alert["first_seen_ms"]), (1, 8, 0))

    def test_pipeline_cli_passes_confidence_to_detector(self):
        class FakeFrames(Frames):
            def __init__(self, path):
                pass

            def close(self):
                pass

        class FakeDetector(Detector):
            def __init__(self, weights, confidence, image_size):
                received.append((confidence, image_size))

        received = []
        with tempfile.TemporaryDirectory() as directory:
            args = ["run_pipeline", "example.mp4", "--video-id", "test-cli", "--start", "2026-01-01T12:00:00+00:00",
                    "--database", str(Path(directory) / "analysis.db"), "--confidence", "0.1", "--imgsz", "1280"]
            with patch("sys.argv", args), patch("backend.run_pipeline.VideoFrames", FakeFrames), patch("backend.run_pipeline.YoloDetector", FakeDetector):
                main()
        self.assertEqual(received, [(0.1, 1280)])


if __name__ == "__main__":
    unittest.main()