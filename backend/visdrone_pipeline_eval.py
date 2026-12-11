import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import motmetrics as mm

from backend.evaluate import sha256_file
from backend.paths import run_database
from backend.visdrone import read_annotations
from backend.visdrone_tracking import summarize, tracking_frame


def evaluate_pipeline(database, video_id, dataset, mapping):
    database = Path(database).resolve()
    dataset = Path(dataset)
    if not database.is_file():
        raise ValueError("Analysis database does not exist")
    if not isinstance(mapping, dict):
        raise ValueError("Mapping must be a JSON object")
    sequence = mapping.get("sequence")
    frames = mapping.get("frames")
    if not isinstance(sequence, str) or sequence in ("", ".", "..") or Path(sequence).name != sequence:
        raise ValueError("Invalid sequence in mapping")
    if not isinstance(frames, list) or not frames or mapping.get("frame_count") != len(frames):
        raise ValueError("Invalid frame count in mapping")
    for index, frame in enumerate(frames):
        source_number = index + 1
        if not isinstance(frame, dict) or frame.get("video_frame") != index or frame.get("source_frame") != source_number or frame.get("source_file") != f"{source_number:07d}.jpg":
            raise ValueError("Frame mapping must match consecutive one-based source images")
        source = dataset / "sequences" / sequence / frame["source_file"]
        if not source.is_file() or sha256_file(source) != frame.get("sha256"):
            raise ValueError(f"Source frame hash mismatch: {source_number}")
    annotation = dataset / "annotations" / f"{sequence}.txt"
    annotations = defaultdict(list)
    for record in read_annotations(annotation, "mot"):
        annotations[record["frame_number"]].append(record)
    accumulator = mm.MOTAccumulator(auto_id=True)
    ignored_count = 0
    untracked_count = 0
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        video = connection.execute("SELECT source_path, fps FROM videos WHERE id = ?", (video_id,)).fetchone()
        if video is None:
            raise ValueError("Run ID not found in analysis database")
        source_video = Path(video["source_path"])
        if not source_video.is_file() or sha256_file(source_video) != mapping.get("video_sha256"):
            raise ValueError("Encoded source video hash does not match mapping")
        if abs(video["fps"] - mapping["assumed_fps"]) > 0.01:
            raise ValueError("Video FPS does not match mapping")
        records = connection.execute("SELECT id, frame_number, analyzed FROM frames WHERE video_id = ? ORDER BY frame_number", (video_id,)).fetchall()
        if len(records) != len(frames) or any(row["frame_number"] != index or not row["analyzed"] for index, row in enumerate(records)):
            raise ValueError("Every mapped video frame must be indexed and analyzed")
        for index, record in enumerate(records):
            detections = connection.execute("SELECT object_type, track_id, x1, y1, x2, y2 FROM detections WHERE frame_id = ?", (record["id"],)).fetchall()
            untracked_count += sum(item["track_id"] is None for item in detections)
            tracks = [{"object_type": item["object_type"], "track_id": item["track_id"],
                       "box": [item["x1"], item["y1"], item["x2"], item["y2"]]} for item in detections if item["track_id"] is not None]
            ignored_count += tracking_frame(accumulator, annotations[frames[index]["source_frame"]], tracks)
    finally:
        connection.close()
    return {"video_id": video_id, "sequence": sequence, "frame_count": len(frames), "video_sha256": mapping["video_sha256"],
            "annotation_sha256": sha256_file(annotation), "matching_iou": 0.5,
            "tracker_metrics": {**summarize(accumulator), "ignored_predictions": ignored_count},
            "untracked_detections_excluded": untracked_count,
            "note": "Diagnostic metrics using stored pipeline tracker IDs and mapped VisDrone source annotations, not official scores. The converted MP4 is lossy and FPS is assumed. The database does not bind source hashes at ingestion; this check validates the current files and mapping. Untracked detections and unscored categories are excluded; ignored-region policy matches the sequence diagnostic."}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a converted MOT video's saved pipeline output against its source annotations.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output parent must exist and output must be new")
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    report = evaluate_pipeline(args.database or run_database(args.video_id), args.video_id, args.dataset, mapping)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Evaluated {report['frame_count']} pipeline frames; report: {args.output}")


if __name__ == "__main__":
    main()