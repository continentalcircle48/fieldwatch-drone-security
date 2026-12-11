import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend.api import main
from backend.api.main import app
from backend.paths import RUNS_DIR, VIDEOS_DIR
from backend.store.index import FrameIndex


class ApiTests(unittest.TestCase):
    def setUp(self):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        self.run_temp = tempfile.TemporaryDirectory(prefix="api-test-", dir=RUNS_DIR)
        self.video_temp = tempfile.TemporaryDirectory(prefix="api-test-", dir=VIDEOS_DIR)
        self.run_dir = Path(self.run_temp.name)
        self.video = Path(self.video_temp.name) / "clip.mp4"
        self.video.write_bytes(b"0123456789abcdef")
        self.run_id = self.run_dir.name
        self.database = self.run_dir / "analysis.db"
        index = FrameIndex(self.database)
        index.connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", (self.run_id, str(self.video), 30, "2026-01-01T23:00:00+00:00"))
        frame_id = index.add_frame(self.run_id, 0, 0, "2026-01-01T23:00:00+00:00")
        self.unsampled = index.add_frame(self.run_id, 1, 1000, "2026-01-01T23:00:01+00:00")
        index.add_detections(frame_id, [("car", 4, 0.9, 10, 20, 50, 80, "Gate", 2)])
        index.connection.execute("INSERT INTO events (frame_id, object_type, track_id, zone, message, entity_id, event_type) VALUES (?, ?, ?, ?, ?, ?, ?)", (frame_id, "car", 4, "Gate", "Car entered Gate", 2, "zone_entry"))
        index.connection.execute("INSERT INTO alerts (frame_id, type, severity, zone, track_id, first_seen_ms, message, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (frame_id, "test_alert", "high", "Gate", 4, 0, "Review Gate", 2))
        index.connection.commit()
        index.close()
        self.client = TestClient(app)

    def tearDown(self):
        self.run_temp.cleanup()
        self.video_temp.cleanup()

    def test_runs_and_read_only_evidence_endpoints(self):
        with mock.patch.object(main, "FEATURED_RUNS", Path(self.run_temp.name) / "no-curation.json"):
            response = self.client.get("/api/runs")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(any(run["id"] == self.run_id for run in response.json()["runs"]))
        self.assertNotIn("source_path", next(run for run in response.json()["runs"] if run["id"] == self.run_id))
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/detections", params={"object_type": "CAR"}).json()["total"], 1)
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/detections", params={"start_ms": 1000, "limit": 0}).status_code, 422)
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/events").json()["events"][0]["event_type"], "zone_entry")
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/alerts").json()["alerts"][0]["severity"], "high")
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/search", params={"q": "car"}).json()["kind"], "object")
        self.assertEqual(self.client.post(f"/api/runs/{self.run_id}/ask", json={"question": "Were there alerts?"}).json()["evidence"][0]["frame_number"], 0)

    def test_video_range_requests_and_path_isolation(self):
        response = self.client.get(f"/api/runs/{self.run_id}/video", headers={"Range": "bytes=2-5"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, b"2345")
        self.assertEqual(response.headers["content-range"], "bytes 2-5/16")
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/video", headers={"Range": "bytes=99-100"}).status_code, 416)
        self.assertEqual(self.client.get("/api/runs/../secrets/video").status_code, 404)

    def test_entity_history_is_scoped_and_paginated(self):
        index = FrameIndex(self.database)
        index.add_detections(self.unsampled, [("car", 4, 0.8, 11, 20, 51, 80, None, 2)])
        other_frame = index.add_frame("other-run", 2, 2000, "2026-01-01T23:00:02+00:00")
        index.add_detections(other_frame, [("person", 5, 0.7, 1, 2, 3, 4, None, 2)])
        index.connection.commit()
        index.close()
        entities = self.client.get(f"/api/runs/{self.run_id}/entities").json()
        self.assertEqual(entities["total"], 1)
        self.assertEqual(entities["entities"][0]["observations"], 2)
        response = self.client.get(f"/api/runs/{self.run_id}/entities/2", params={"limit": 1, "offset": 1})
        self.assertEqual(response.status_code, 200)
        history = response.json()
        self.assertEqual(history["entity"]["last_seen_ms"], 1000)
        self.assertEqual(history["observations"][0]["frame_number"], 1)
        self.assertEqual(history["event_total"], 1)
        self.assertEqual(history["events"][0]["event_type"], "zone_entry")
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/entities/99").status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/entities/2", params={"limit": 101}).status_code, 422)

    def test_unknown_run_returns_not_found(self):
        self.assertEqual(self.client.get("/api/runs/not-a-real-run").status_code, 404)

    def test_question_failure_returns_default_message(self):
        with mock.patch.object(main, "answer_question", side_effect=RuntimeError("answer service down")), \
                self.assertLogs("backend.api.main", level="ERROR"):
            response = self.client.post(f"/api/runs/{self.run_id}/ask", json={"question": "What happened?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["mode"], "fallback")
        self.assertIn("couldn't answer", response.json()["answer"])
        self.assertEqual(response.json()["evidence"], [])

    def test_ground_truth_verdicts_and_source_size(self):
        before = self.client.get(f"/api/runs/{self.run_id}").json()
        self.assertFalse(before["has_ground_truth"])
        self.assertIsNone(before["width"])
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/ground_truth").json()["total"], 0)
        index = FrameIndex(self.database)
        frame_id = index.connection.execute("SELECT id FROM frames WHERE frame_number=0").fetchone()[0]
        index.connection.execute("UPDATE detections SET verdict='fp:background', activity='stationary'")
        index.connection.execute("INSERT INTO video_info VALUES (?, 3840, 2160, 'VisDrone')", (self.run_id,))
        index.connection.execute("INSERT INTO ground_truth (frame_id, object_type, track_id, x1, y1, x2, y2, matched, cause) VALUES (?, 'person', 3, 1, 2, 9, 20, 0, 'missed')", (frame_id,))
        index.connection.execute("INSERT INTO telemetry (frame_id, battery_percent, altitude_m, source, motion) VALUES (?, 76, 25, 'simulated', 'hovering')", (frame_id,))
        index.connection.commit()
        index.close()
        after = self.client.get(f"/api/runs/{self.run_id}").json()
        self.assertTrue(after["has_ground_truth"])
        self.assertEqual((after["width"], after["height"]), (3840, 2160))
        truth = self.client.get(f"/api/runs/{self.run_id}/ground_truth", params={"start_ms": 0, "end_ms": 0}).json()
        self.assertEqual(truth["ground_truth"][0]["cause"], "missed")
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/ground_truth", params={"start_ms": 5, "end_ms": 1}).status_code, 422)
        detection = self.client.get(f"/api/runs/{self.run_id}/detections").json()["detections"][0]
        self.assertEqual((detection["verdict"], detection["activity"]), ("fp:background", "stationary"))
        frame = self.client.get(f"/api/runs/{self.run_id}/frames").json()["frames"][0]
        self.assertEqual((frame["truth_total"], frame["truth_missed"], frame["false_positives"], frame["motion"]), (1, 1, 1, "hovering"))


if __name__ == "__main__":
    unittest.main()
