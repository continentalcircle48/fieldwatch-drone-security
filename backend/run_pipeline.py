import argparse
import json
from datetime import datetime
from pathlib import Path

import yaml

from backend.pipeline.detector import YoloDetector
from backend.pipeline.entities import EntityResolver, find_zone
from backend.pipeline.sampler import VideoFrames
from backend.pipeline.telemetry import scenario_time, simulated_telemetry
from backend.paths import default_run_id, model_path, run_database
from backend.rules.engine import RuleEngine
from backend.store.index import FrameIndex


def process_video(index, video_id, source_path, frames, detector, start, zones, config, sample_ms=200, battery_end=30):
    if sample_ms <= 0:
        raise ValueError("Sample interval must be positive")
    if not 0 <= battery_end <= 100:
        raise ValueError("Ending battery percentage must be between 0 and 100")
    scenario_time(start, 0)
    duration_ms = round(frames.frame_count * 1000 / frames.fps)
    engine = RuleEngine(config)
    resolver = EntityResolver(max_gap_ms=min(2000, config["max_observation_gap_seconds"] * 1000))
    entity_zones = {}
    next_sample = 0
    count = 0
    with index.connection:
        index.connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", (video_id, str(source_path), frames.fps, start.isoformat()))
        for number, timestamp_ms, image in frames:
            frame_id = index.add_frame(video_id, number, timestamp_ms, scenario_time(start, timestamp_ms).isoformat(), commit=False)
            count += 1
            if timestamp_ms < next_sample:
                continue
            next_sample = timestamp_ms + sample_ms
            height, width = image.shape[:2]
            detections = detector.detect(image)
            for detection in detections:
                detection["zone"] = find_zone(detection["box"], width, height, zones)
            resolver.assign(timestamp_ms, detections, width, height)
            index.add_detections(frame_id, [(d["object_type"], d["track_id"], d["confidence"], *d["box"], d["zone"], d.get("entity_id")) for d in detections], commit=False)
            telemetry = simulated_telemetry(timestamp_ms, duration_ms, battery_end=battery_end)
            index.connection.execute("INSERT INTO telemetry (frame_id, battery_percent, altitude_m, source) VALUES (?, ?, ?, ?)", (frame_id, telemetry["battery_percent"], telemetry["altitude_m"], telemetry["source"]))
            for detection in detections:
                track_id = detection["track_id"]
                entity_id = detection.get("entity_id")
                if entity_id is None:
                    continue
                zone = detection["zone"]
                object_type = detection["object_type"]
                if entity_id not in entity_zones:
                    index.connection.execute("INSERT INTO entities (video_id, entity_id, object_type, first_seen_ms, last_seen_ms) VALUES (?, ?, ?, ?, ?)", (video_id, entity_id, object_type, timestamp_ms, timestamp_ms))
                    message = f"{object_type.capitalize()} first observed" + (f" in {zone}" if zone else "") + "."
                    index.connection.execute("INSERT INTO events (frame_id, object_type, track_id, zone, message, entity_id, event_type) VALUES (?, ?, ?, ?, ?, ?, ?)", (frame_id, object_type, track_id, zone, message, entity_id, "first_sighting"))
                else:
                    previous_zone = entity_zones[entity_id]
                    index.connection.execute("UPDATE entities SET last_seen_ms = ? WHERE video_id = ? AND entity_id = ?", (timestamp_ms, video_id, entity_id))
                    if previous_zone != zone:
                        if previous_zone:
                            index.connection.execute("INSERT INTO events (frame_id, object_type, track_id, zone, message, entity_id, event_type) VALUES (?, ?, ?, ?, ?, ?, ?)", (frame_id, object_type, track_id, previous_zone, f"{object_type.capitalize()} observed leaving {previous_zone}.", entity_id, "zone_exit"))
                        if zone:
                            index.connection.execute("INSERT INTO events (frame_id, object_type, track_id, zone, message, entity_id, event_type) VALUES (?, ?, ?, ?, ?, ?, ?)", (frame_id, object_type, track_id, zone, f"{object_type.capitalize()} observed entering {zone}.", entity_id, "zone_entry"))
                            index.connection.execute("UPDATE entities SET visit_count = visit_count + 1 WHERE video_id = ? AND entity_id = ?", (video_id, entity_id))
                entity_zones[entity_id] = zone
            for alert in engine.evaluate(timestamp_ms, scenario_time(start, timestamp_ms), detections, telemetry):
                index.connection.execute("INSERT INTO alerts (frame_id, type, severity, zone, track_id, first_seen_ms, message, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (frame_id, alert["type"], alert["severity"], alert["zone"], alert["track_id"], alert["first_seen_ms"], alert["message"], alert["entity_id"]))
        if count == 0:
            raise ValueError("Video contains no decodable frames")
    return count


def main():
    parser = argparse.ArgumentParser(description="Index and analyze a local video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--video-id", help="Default: <video-filename>_<model>_<imgsz>")
    parser.add_argument("--start", required=True, help="ISO-8601 scenario start with timezone")
    parser.add_argument("--database", type=Path, help="Default: data/outputs/runs/<video-id>/analysis.db")
    parser.add_argument("--zones", type=Path, help="JSON mapping zone names to normalized polygon coordinates")
    parser.add_argument("--rules", type=Path, default=Path("backend/rules/rules.yaml"))
    parser.add_argument("--sample-ms", type=int, default=200, help="Tracking interval in milliseconds (default: 200, approximately 5 fps)")
    parser.add_argument("--battery-end", type=float, default=30, help="Simulated ending battery percentage (default: 30)")
    parser.add_argument("--weights", default="yolo11n.pt", help="Bare names resolve to models/<name>")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size, a multiple of 32 (default: 640)")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detector confidence threshold (default: 0.25)")
    args = parser.parse_args()
    zones = json.loads(args.zones.read_text(encoding="utf-8")) if args.zones else {}
    config = yaml.safe_load(args.rules.read_text(encoding="utf-8"))
    args.video_id = args.video_id or default_run_id(args.video, args.weights, args.imgsz)
    try:
        database = args.database or run_database(args.video_id)
    except ValueError as error:
        parser.error(str(error))
    database.parent.mkdir(parents=True, exist_ok=True)
    index = FrameIndex(database)
    if index.connection.execute("SELECT 1 FROM videos WHERE id = ?", (args.video_id,)).fetchone():
        index.close()
        parser.error(f"Run '{args.video_id}' already exists in {database}; pass a different --video-id")
    frames = VideoFrames(args.video)
    try:
        count = process_video(index, args.video_id, args.video.resolve(), frames, YoloDetector(model_path(args.weights), confidence=args.confidence, image_size=args.imgsz), datetime.fromisoformat(args.start), zones, config, args.sample_ms, args.battery_end)
        print(f"Indexed {count} frames for run '{args.video_id}' in {database}")
    finally:
        frames.close()
        index.close()


if __name__ == "__main__":
    main()