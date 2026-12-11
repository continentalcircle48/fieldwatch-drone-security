PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    video_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp_ms INTEGER NOT NULL CHECK(timestamp_ms >= 0),
    scenario_time TEXT NOT NULL,
    analyzed INTEGER NOT NULL DEFAULT 0 CHECK(analyzed IN (0, 1)),
    caption TEXT,
    UNIQUE(video_id, frame_number)
);

CREATE INDEX IF NOT EXISTS frames_time_idx ON frames(video_id, timestamp_ms);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    object_type TEXT NOT NULL,
    track_id INTEGER,
    confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    zone TEXT,
    entity_id INTEGER,
    activity TEXT
);

CREATE INDEX IF NOT EXISTS detections_object_idx ON detections(object_type, frame_id);

CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    fps REAL NOT NULL,
    scenario_start TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry (
    frame_id INTEGER PRIMARY KEY REFERENCES frames(id) ON DELETE CASCADE,
    battery_percent REAL NOT NULL,
    altitude_m REAL NOT NULL,
    source TEXT NOT NULL,
    location TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    object_type TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    zone TEXT,
    message TEXT NOT NULL,
    entity_id INTEGER,
    event_type TEXT NOT NULL DEFAULT 'first_sighting'
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    severity TEXT NOT NULL,
    zone TEXT,
    track_id INTEGER,
    first_seen_ms INTEGER NOT NULL,
    message TEXT NOT NULL,
    entity_id INTEGER
);

CREATE TABLE IF NOT EXISTS entities (
    video_id TEXT NOT NULL,
    entity_id INTEGER NOT NULL,
    object_type TEXT NOT NULL,
    first_seen_ms INTEGER NOT NULL,
    last_seen_ms INTEGER NOT NULL,
    visit_count INTEGER NOT NULL DEFAULT 0,
    label TEXT,
    PRIMARY KEY (video_id, entity_id)
);

CREATE TABLE IF NOT EXISTS video_info (
    video_id TEXT PRIMARY KEY,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    source TEXT
);

CREATE TABLE IF NOT EXISTS ground_truth (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    object_type TEXT NOT NULL,
    track_id INTEGER,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    matched INTEGER NOT NULL CHECK(matched IN (0, 1)),
    cause TEXT
);

CREATE INDEX IF NOT EXISTS ground_truth_frame_idx ON ground_truth(frame_id);