import sqlite3
import tempfile
import unittest
from pathlib import Path

from backend.store.index import FrameIndex


class FrameIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = FrameIndex(":memory:")
        self.addCleanup(self.index.close)
        self.first = self.index.add_frame("patrol", 0, 0, "2026-01-01T23:59:59+00:00")
        self.second = self.index.add_frame("patrol", 1, 1000, "2026-01-02T00:00:00+00:00")
        self.index.add_frame("other", 0, 0, "2026-01-01T23:59:59+00:00")

    def test_time_search_includes_unsampled_frames_and_is_video_scoped(self):
        frames = self.index.search_frames("patrol", start_ms=1000, end_ms=1000)
        self.assertEqual([frame["frame_number"] for frame in frames], [1])
        self.assertEqual(frames[0]["analyzed"], 0)

    def test_object_search_returns_distinct_analyzed_frames(self):
        truck = ("truck", 3, 0.9, 0, 0, 10, 10, "Gate", 1)
        self.index.add_detections(self.first, [truck, truck])
        self.index.add_detections(self.second, [])
        frames = self.index.search_frames("patrol", object_type="TRUCK")
        self.assertEqual([frame["frame_number"] for frame in frames], [0])
        self.assertEqual(frames[0]["analyzed"], 1)
        self.assertEqual(self.index.search_frames("patrol")[1]["analyzed"], 1)

    def test_existing_database_is_migrated_without_losing_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.db"
            connection = sqlite3.connect(path)
            connection.executescript("""
                CREATE TABLE frames (id INTEGER PRIMARY KEY, video_id TEXT NOT NULL, frame_number INTEGER NOT NULL,
                    timestamp_ms INTEGER NOT NULL, scenario_time TEXT NOT NULL, analyzed INTEGER NOT NULL DEFAULT 0,
                    caption TEXT, UNIQUE(video_id, frame_number));
                CREATE TABLE detections (id INTEGER PRIMARY KEY, frame_id INTEGER NOT NULL, object_type TEXT NOT NULL,
                    track_id INTEGER, confidence REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL,
                    x2 REAL NOT NULL, y2 REAL NOT NULL, zone TEXT);
                CREATE TABLE events (id INTEGER PRIMARY KEY, frame_id INTEGER NOT NULL, object_type TEXT NOT NULL,
                    track_id INTEGER NOT NULL, zone TEXT, message TEXT NOT NULL);
                CREATE TABLE alerts (id INTEGER PRIMARY KEY, frame_id INTEGER NOT NULL, type TEXT NOT NULL,
                    severity TEXT NOT NULL, zone TEXT, track_id INTEGER, first_seen_ms INTEGER NOT NULL, message TEXT NOT NULL);
                INSERT INTO frames (video_id, frame_number, timestamp_ms, scenario_time) VALUES ('old', 0, 0, 'old-time');
            """)
            connection.close()
            migrated = FrameIndex(path)
            try:
                self.assertEqual(migrated.search_frames("old")[0]["scenario_time"], "old-time")
                columns = {row["name"] for row in migrated.connection.execute("PRAGMA table_info(events)")}
                self.assertTrue({"entity_id", "event_type"}.issubset(columns))
            finally:
                migrated.close()


if __name__ == "__main__":
    unittest.main()