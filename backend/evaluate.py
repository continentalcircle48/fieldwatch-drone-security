import argparse
import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from backend.paths import run_database, run_dir, safe_stem


def validate_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("A bounding box must contain four coordinates")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in box):
        raise ValueError("Bounding box coordinates must be finite numbers")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Bounding boxes must have positive width and height")


def box_iou(first, second):
    validate_box(first)
    validate_box(second)
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def evaluate_frame(ground_truth, predictions, iou_threshold=0.5):
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be greater than zero and at most one")
    for item in ground_truth + predictions:
        if not isinstance(item.get("object_type"), str) or not item["object_type"]:
            raise ValueError("Every object needs an object_type")
        validate_box(item["box"])
    for prediction in predictions:
        confidence = prediction.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Prediction confidence must be between zero and one")
    counts = defaultdict(lambda: {"true_positive": 0, "false_positive": 0, "false_negative": 0})
    unmatched = set(range(len(ground_truth)))
    for prediction in sorted(predictions, key=lambda item: item["confidence"], reverse=True):
        object_type = prediction["object_type"]
        candidates = [(box_iou(prediction["box"], ground_truth[index]["box"]), index)
                      for index in sorted(unmatched) if ground_truth[index]["object_type"] == object_type]
        overlap, index = max(candidates, default=(0, None), key=lambda candidate: candidate[0])
        if index is not None and overlap >= iou_threshold:
            unmatched.remove(index)
            counts[object_type]["true_positive"] += 1
        else:
            counts[object_type]["false_positive"] += 1
    for index in unmatched:
        counts[ground_truth[index]["object_type"]]["false_negative"] += 1
    return dict(counts)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_run(database, video_id, annotations, iou_threshold=0.5):
    database = Path(database).resolve()
    if not database.is_file():
        raise ValueError("Analysis database does not exist")
    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a JSON object")
    annotation_status = annotations.get("annotation_status", "Not provided; annotation provenance is unknown.")
    if not isinstance(annotation_status, str) or not annotation_status.strip():
        raise ValueError("Annotation status must be a nonempty string")
    classes = annotations.get("classes")
    if not isinstance(classes, list) or not classes or any(not isinstance(item, str) or not item for item in classes) or len(set(classes)) != len(classes):
        raise ValueError("Annotations must specify distinct nonempty class names")
    frames = annotations.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Annotations must contain at least one reviewed frame")
    if any(not isinstance(frame, dict) or frame.get("reviewed") is not True or not isinstance(frame.get("objects"), list)
           or isinstance(frame.get("frame_number"), bool) or not isinstance(frame.get("frame_number"), int)
           or frame["frame_number"] < 0 for frame in frames):
        raise ValueError("Every annotation frame needs a nonnegative frame number, reviewed=true, and objects list")
    if len({frame["frame_number"] for frame in frames}) != len(frames):
        raise ValueError("Annotation frame numbers must be unique")
    for frame in frames:
        for item in frame["objects"]:
            if not isinstance(item, dict) or item.get("object_type") not in classes:
                raise ValueError("Every labeled object must have an included class")
            validate_box(item.get("box"))
    evaluate_frame([], [], iou_threshold)
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        video = connection.execute("SELECT source_path FROM videos WHERE id = ?", (video_id,)).fetchone()
        if video is None:
            raise ValueError("Run ID not found in analysis database")
        source = Path(video["source_path"])
        if not source.is_file():
            raise ValueError("Source video is unavailable")
        source_hash = sha256_file(source)
        if annotations.get("source_sha256") != source_hash:
            raise ValueError("Annotation source SHA-256 does not match the video")
        total = {name: {"true_positive": 0, "false_positive": 0, "false_negative": 0} for name in classes}
        frame_results = []
        for frame in sorted(frames, key=lambda item: item["frame_number"]):
            record = connection.execute("SELECT id, analyzed, timestamp_ms FROM frames WHERE video_id = ? AND frame_number = ?", (video_id, frame["frame_number"])).fetchone()
            if record is None or not record["analyzed"]:
                raise ValueError(f"Frame {frame['frame_number']} is missing or was not analyzed in this run")
            rows = connection.execute("SELECT object_type, confidence, x1, y1, x2, y2 FROM detections WHERE frame_id = ?", (record["id"],))
            predictions = [{"object_type": row["object_type"], "confidence": row["confidence"], "box": [row["x1"], row["y1"], row["x2"], row["y2"]]}
                           for row in rows if row["object_type"] in classes]
            counts = evaluate_frame(frame["objects"], predictions, iou_threshold)
            for name, result in counts.items():
                for key, value in result.items():
                    total[name][key] += value
            frame_results.append({"frame_number": frame["frame_number"], "timestamp_ms": record["timestamp_ms"], "counts": counts})
    finally:
        connection.close()
    for result in total.values():
        true_positive = result["true_positive"]
        predicted = true_positive + result["false_positive"]
        actual = true_positive + result["false_negative"]
        result["precision"] = true_positive / predicted if predicted else None
        result["recall"] = true_positive / actual if actual else None
    return {"video_id": video_id, "source_sha256": source_hash, "annotation_status": annotation_status, "classes": classes,
            "iou_threshold": iou_threshold, "reviewed_frames": len(frames), "by_class": total, "frames": frame_results,
            "note": "Confidence-ordered one-to-one class/IoU matching on reviewed frames and listed classes only; predictions are stored tracking outputs, not raw detector outputs. Metrics depend on annotation quality and sample size. Source hash verifies the current file, not what was originally processed by an older database."}


def main():
    parser = argparse.ArgumentParser(description="Evaluate stored tracking outputs against reviewed frame annotations.")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--database", type=Path, help="Default: run database")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="Default: evaluation-<annotation-file>.json in the run folder")
    args = parser.parse_args()
    try:
        database = args.database or run_database(args.video_id)
        output = args.output or run_dir(args.video_id) / f"evaluation-{safe_stem(args.annotations)}.json"
        if not output.parent.is_dir() or output.exists():
            raise ValueError("Output parent must exist and output must not already exist")
        annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
        result = evaluate_run(database, args.video_id, annotations, args.iou)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
        print(f"Evaluated {result['reviewed_frames']} reviewed frames; report: {output}")
    except (ValueError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()