import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import motmetrics as mm
import numpy as np
import psutil
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from backend.evaluate import box_iou, sha256_file
from backend.paths import model_path
from backend.pipeline.detector import YoloDetector
from backend.visdrone import evaluate_annotations, read_annotations


COCO_CLASSES = {"person": 0, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
SCORED_CLASSES = {"person", "car", "truck", "bus"}


def tracker_inputs(predictions, shape):
    values = [[*item["box"], item["confidence"], COCO_CLASSES[item["object_type"]]] for item in predictions]
    return Boxes(np.asarray(values, dtype=np.float32).reshape(-1, 6), shape)


def tracking_frame(accumulator, records, tracks, iou_threshold=0.5, ignore_overlap=0.5):
    ground_truth = [record for record in records if record["score"] == 1 and record["object_type"] in SCORED_CLASSES]
    ignored = [record["box"] for record in records if record["score"] == 0 or record["object_type"] not in SCORED_CLASSES]
    filtered = []
    ignored_count = 0
    for track in tracks:
        if track["object_type"] not in SCORED_CLASSES:
            continue
        box = track["box"]
        has_match = any(item["object_type"] == track["object_type"] and box_iou(item["box"], box) >= iou_threshold for item in ground_truth)
        area = (box[2] - box[0]) * (box[3] - box[1])
        overlaps_ignore = any(max(0, min(box[2], region[2]) - max(box[0], region[0])) *
                              max(0, min(box[3], region[3]) - max(box[1], region[1])) / area >= ignore_overlap for region in ignored)
        if overlaps_ignore and not has_match:
            ignored_count += 1
        else:
            filtered.append(track)
    distances = np.full((len(ground_truth), len(filtered)), np.nan)
    for row, item in enumerate(ground_truth):
        for column, track in enumerate(filtered):
            if item["object_type"] == track["object_type"]:
                overlap = box_iou(item["box"], track["box"])
                if overlap >= iou_threshold:
                    distances[row, column] = 1 - overlap
    ground_ids = [item["track_id"] * 16 + COCO_CLASSES[item["object_type"]] for item in ground_truth]
    track_ids = [item["track_id"] * 16 + COCO_CLASSES[item["object_type"]] for item in filtered]
    if len(set(ground_ids)) != len(ground_ids) or len(set(track_ids)) != len(track_ids):
        raise ValueError("Duplicate object IDs in one frame")
    accumulator.update(ground_ids, track_ids, distances)
    return ignored_count


def summarize(accumulator):
    metrics = ["num_frames", "num_objects", "num_matches", "num_misses", "num_false_positives",
               "num_switches", "num_fragmentations", "mostly_tracked", "mostly_lost", "precision", "recall", "idf1"]
    row = mm.metrics.create().compute(accumulator, metrics=metrics, name="sequence").iloc[0]
    return {name: None if not np.isfinite(row[name]) else int(row[name]) if name.startswith("num_") or name in ("mostly_tracked", "mostly_lost") else float(row[name]) for name in metrics}


def score_raw_sequence(records, frames):
    classes = sorted(SCORED_CLASSES)
    totals = {name: {"true_positive": 0, "false_positive": 0, "false_negative": 0, "ignored_predictions": 0} for name in classes}
    for frame in frames:
        counts = evaluate_annotations(records.get(frame["frame_number"], []), frame["raw_detections"], classes)
        for name, result in counts.items():
            for key, value in result.items():
                totals[name][key] += value
    for result in totals.values():
        true_positive = result["true_positive"]
        predicted = true_positive + result["false_positive"]
        actual = true_positive + result["false_negative"]
        result["precision"] = true_positive / predicted if predicted else None
        result["recall"] = true_positive / actual if actual else None
    return totals


def compare_sequence(dataset, sequence, detector, trackers, frame_limit=60, image_size=1280):
    dataset = Path(dataset)
    if frame_limit <= 0 or image_size <= 0:
        raise ValueError("Frame limit and image size must be positive")
    if not sequence or sequence in (".", "..") or Path(sequence).name != sequence:
        raise ValueError("Sequence must be a folder name")
    annotation = dataset / "annotations" / f"{sequence}.txt"
    sequence_dir = dataset / "sequences" / sequence
    records = defaultdict(list)
    for record in read_annotations(annotation, "mot"):
        if record["frame_number"] <= frame_limit:
            records[record["frame_number"]].append(record)
    accumulators = {name: mm.MOTAccumulator(auto_id=True) for name in trackers}
    tracker_seconds = {name: 0.0 for name in trackers}
    ignored_counts = {name: 0 for name in trackers}
    inference_seconds = 0.0
    results = []
    process = psutil.Process()
    sampled_rss = process.memory_info().rss
    started = time.perf_counter()
    for frame_number in range(1, frame_limit + 1):
        frame_path = sequence_dir / f"{frame_number:07d}.jpg"
        image = cv2.imread(str(frame_path))
        if image is None:
            raise ValueError(f"Cannot decode source frame: {frame_path}")
        inference_start = time.perf_counter()
        predictions = detector.detect_raw(image)
        inference_seconds += time.perf_counter() - inference_start
        outputs = {}
        for name, tracker in trackers.items():
            tracker_start = time.perf_counter()
            rows = tracker.update(tracker_inputs(predictions, image.shape[:2]), image)
            tracker_seconds[name] += time.perf_counter() - tracker_start
            names = {value: key for key, value in COCO_CLASSES.items()}
            tracks = [{"box": row[:4].tolist(), "track_id": int(row[4]), "confidence": float(row[5]),
                       "object_type": names[int(row[6])]} for row in rows]
            ignored_counts[name] += tracking_frame(accumulators[name], records[frame_number], tracks)
            outputs[name] = tracks
        sampled_rss = max(sampled_rss, process.memory_info().rss)
        results.append({"frame_number": frame_number, "image": frame_path.name, "sha256": sha256_file(frame_path),
                        "raw_detections": predictions, "tracks": outputs})
        if frame_number % 10 == 0:
            print(f"Processed {frame_number}/{frame_limit} MOT frames", flush=True)
    elapsed = time.perf_counter() - started
    return {"sequence": sequence, "split": "MOT validation", "frame_count": frame_limit,
            "annotation_sha256": sha256_file(annotation), "matching_iou": 0.5,
            "class_mapping": {"1,2": "person", "4": "car", "6": "truck", "9": "bus"},
            "image_size": image_size, "raw_inference_seconds": inference_seconds, "tracker_seconds": tracker_seconds,
            "wall_seconds_including_decode_hash_and_metrics": elapsed, "sampled_rss_bytes": sampled_rss,
            "raw_detection_metrics": score_raw_sequence(records, results),
            "tracker_metrics": {name: {**summarize(accumulator), "ignored_predictions": ignored_counts[name]}
                                for name, accumulator in accumulators.items()}, "frames": results,
            "note": "Diagnostic MOT metrics on original consecutive one-based frames, not official VisDrone scores. Predictions are shared raw detections; BoT-SORT uses default sparse optical flow and no ReID. Person merges categories 1 and 2; vans and other unscored categories are ignored. Unmatched predictions overlapping ignored regions by 50% of their own area are ignored. Timing includes first-call warmup but excludes model construction; RSS sampled between frames can miss peaks."}


def main():
    parser = argparse.ArgumentParser(description="Compare trackers using identical raw detections on a VisDrone MOT sequence.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--model-kind", choices=("coco", "visdrone"), default="coco")
    parser.add_argument("--inference", choices=("whole", "tiled"), default="whole")
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--rescore-report", type=Path, help="Score raw detections in an existing comparison without rerunning inference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output parent must exist and output must be new")
    if args.sequence in ("", ".", "..") or Path(args.sequence).name != args.sequence:
        parser.error("Sequence must be a folder name")
    if args.rescore_report:
        source = json.loads(args.rescore_report.read_text(encoding="utf-8"))
        frames = source.get("frames")
        if source.get("sequence") != args.sequence or not isinstance(frames, list) or not frames or source.get("frame_count") != len(frames) or source.get("matching_iou") != 0.5:
            parser.error("Saved report sequence or frame count does not match")
        annotation = args.dataset / "annotations" / f"{args.sequence}.txt"
        if sha256_file(annotation) != source.get("annotation_sha256"):
            parser.error("MOT annotation hash does not match saved report")
        records = defaultdict(list)
        for record in read_annotations(annotation, "mot"):
            records[record["frame_number"]].append(record)
        for index, frame in enumerate(frames, 1):
            if frame.get("frame_number") != index or frame.get("image") != f"{index:07d}.jpg":
                parser.error("Saved report must contain consecutive one-based source frames")
            path = args.dataset / "sequences" / args.sequence / frame["image"]
            if Path(frame["image"]).name != frame["image"] or sha256_file(path) != frame["sha256"]:
                parser.error("MOT image hash does not match saved report")
        report = {"sequence": args.sequence, "frame_count": source["frame_count"], "model": source.get("model"),
                  "model_kind": source.get("model_kind", "not recorded"), "image_size": source.get("image_size"),
                  "confidence": source.get("confidence"), "source_report": str(args.rescore_report),
                  "model_sha256": source.get("model_sha256"), "source_report_sha256": sha256_file(args.rescore_report),
                  "annotation_sha256": source["annotation_sha256"], "raw_detection_metrics": score_raw_sequence(records, source["frames"]),
                  "note": "Rescored saved raw detections without rerunning inference, using the diagnostic class/ignore mapping in the source report; not official VisDrone metrics."}
        if source.get("model_kind") == "visdrone":
            report["note"] += " Independence of this MOT sequence from model training is unverified; deployment licensing requires separate review."
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
        print(f"Rescored {report['frame_count']} frames; report: {args.output}")
        return
    weights = Path(model_path(args.weights))
    if not weights.is_file():
        parser.error("Model weights must already exist locally")
    if args.inference == "tiled" and args.model_kind != "coco":
        parser.error("Tiled tracking comparison currently supports COCO models only")
    if args.inference == "tiled":
        from backend.pipeline.tiled_detector import TiledYoloDetector
        detector = TiledYoloDetector(str(weights), confidence=args.confidence, image_size=args.imgsz,
                                     tile_size=args.tile_size, overlap=args.overlap)
    elif args.model_kind == "visdrone":
        from backend.pipeline.aerial_detector import VisDroneDetector
        detector = VisDroneDetector(str(weights), confidence=args.confidence, image_size=args.imgsz)
    else:
        detector = YoloDetector(str(weights), confidence=args.confidence, image_size=args.imgsz)
    configs = {name: Path(check_yaml(f"{name}.yaml")) for name in ("bytetrack", "botsort")}
    trackers = {"bytetrack": BYTETracker(IterableSimpleNamespace(**YAML.load(configs["bytetrack"]))),
                "botsort": BOTSORT(IterableSimpleNamespace(**YAML.load(configs["botsort"])))}
    report = compare_sequence(args.dataset, args.sequence, detector, trackers, args.frames, args.imgsz)
    report.update({"model": args.weights, "model_kind": args.model_kind, "inference": args.inference,
                   "model_sha256": sha256_file(weights), "confidence": args.confidence,
                   "tracker_config_sha256": {name: sha256_file(path) for name, path in configs.items()}})
    if args.inference == "tiled":
        report["tiling"] = {"tile_size": args.tile_size, "overlap": args.overlap,
                            "merge": "class-aware NMS, IoU 0.5", "whole_frame_included": False}
    if args.model_kind == "visdrone":
        report["note"] += " The model is VisDrone-trained; independence between its training data and this MOT validation sequence has not been verified. Deployment licensing requires separate review."
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Compared trackers on {args.frames} frames; report: {args.output}")


if __name__ == "__main__":
    main()