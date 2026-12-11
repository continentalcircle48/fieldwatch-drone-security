import sqlite3
from pathlib import Path


class FrameIndex:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        self.connection.executescript(schema)
        for table, columns in {
            "detections": {"entity_id": "INTEGER", "activity": "TEXT", "verdict": "TEXT"},
            "events": {"entity_id": "INTEGER", "event_type": "TEXT NOT NULL DEFAULT 'first_sighting'"},
            "alerts": {"entity_id": "INTEGER"},
            "telemetry": {"location": "TEXT", "motion": "TEXT"},
            "entities": {"label": "TEXT"},
        }.items():
            existing = {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            for name, definition in columns.items():
                if name not in existing:
                    self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        self.connection.commit()

    def close(self):
        self.connection.close()

    def add_frame(self, video_id, frame_number, timestamp_ms, scenario_time, commit=True):
        cursor = self.connection.execute(
            "INSERT INTO frames (video_id, frame_number, timestamp_ms, scenario_time) VALUES (?, ?, ?, ?)",
            (video_id, frame_number, timestamp_ms, scenario_time),
        )
        if commit:
            self.connection.commit()
        return cursor.lastrowid

    def add_detections(self, frame_id, detections, commit=True):
        self.connection.executemany(
            "INSERT INTO detections (frame_id, object_type, track_id, confidence, x1, y1, x2, y2, zone, entity_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(frame_id, *detection) for detection in detections],
        )
        self.connection.execute("UPDATE frames SET analyzed = 1 WHERE id = ?", (frame_id,))
        if commit:
            self.connection.commit()

    def search_frames(self, video_id, start_ms=None, end_ms=None, object_type=None):
        conditions = ["f.video_id = ?"]
        params = [video_id]
        if start_ms is not None:
            conditions.append("f.timestamp_ms >= ?")
            params.append(start_ms)
        if end_ms is not None:
            conditions.append("f.timestamp_ms <= ?")
            params.append(end_ms)
        if object_type:
            conditions.append("EXISTS (SELECT 1 FROM detections d WHERE d.frame_id = f.id AND d.object_type = ? COLLATE NOCASE)")
            params.append(object_type)
        query = "SELECT f.* FROM frames f WHERE " + " AND ".join(conditions) + " ORDER BY f.frame_number"
        return [dict(row) for row in self.connection.execute(query, params)]