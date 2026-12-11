import argparse
import csv
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import psutil

from backend.evaluate import box_iou, sha256_file, validate_box
from backend.paths import model_path
from backend.pipeline.detector import YoloDetector


VISDRONE_CLASSES = {1: "person", 2: "person", 4: "car", 6: "truck", 9: "bus", 10: "motorcycle"}


def read_annotations(path, task="det"):
    if task not in ("det", "mot"):
        raise ValueError("Task must be det or mot")
    records = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for line_number, row in enumerate(csv.reader(source), 1):
            if not row:
                continue
            expected = 8 if task == "det" else 10
            if len(row) != expected:
                raise ValueError(f"Invalid {task} annotation at line {line_number}: expected {expected} columns")
            try:
                values = [int(value.strip()) for value in row]
            except ValueError as error:
                raise ValueError(f"Non-integer annotation at line {line_number}") from error
            if task == "mot":
                frame_number, track_id, left, top, width, height, score, category, truncation, occlusion = values
                if frame_number < 1:
                    raise ValueError("MOT frame indices must be one-based")
            else:
                left, top, width, height, score, category, truncation, occlusion = values
                frame_number, track_id = None, None
            box = [left, top, left + width, top + height]
            validate_box(box)
            if score not in (0, 1) or not 0 <= category <= 11:
                raise ValueError(f"Invalid annotation score or category at line {line_number}")
            records.append({"frame_number": frame_number, "track_id": track_id, "box": box, "score": score,
                            "category": category, "object_type": VISDRONE_CLASSES.get(category),
                            "truncation": truncation, "occlusion": occlusion})
    return records


def evaluate_annotations(records, predictions, classes, iou_threshold=0.5, ignore_overlap=0.5):
    if not 0 < iou_threshold <= 1 or not 0 < ignore_overlap <= 1:
        raise ValueError("Overlap thresholds must be greater than zero and at most one")
    relevant = [item for item in records if item["score"] == 1 and item["object_type"] in classes]
    ignored = [item["box"] for item in records if item["score"] == 0 or item["object_type"] not in classes]
    counts = {name: {"true_positive": 0, "false_positive": 0, "false_negative": 0, "ignored_predictions": 0} for name in classes}
    unmatched = set(range(len(relevant)))
    for prediction in sorted(predictions, key=lambda item: item["confidence"], reverse=True):
        name = prediction["object_type"]
        if name not in counts:
            continue
        box = prediction["box"]
        validate_box(box)
        candidates = [(box_iou(box, relevant[index]["box"]), index) for index in sorted(unmatched)
                      if relevant[index]["object_type"] == name]
        overlap, index = max(candidates, default=(0, None), key=lambda candidate: candidate[0])
        if index is not None and overlap >= iou_threshold:
            unmatched.remove(index)
            counts[name]["true_positive"] += 1
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        overlaps_ignore = any(max(0, min(box[2], region[2]) - max(box[0], region[0])) *
                              max(0, min(box[3], region[3]) - max(box[1], region[1])) / area >= ignore_overlap
                              for region in ignored)
        counts[name]["ignored_predictions" if overlaps_ignore else "false_positive"] += 1
    for index in unmatched:
        counts[relevant[index]["object_type"]]["false_negative"] += 1
    return counts


def evaluate_det_images(dataset, detector, count=10, seed=20261210, image_size=1280):
    dataset = Path(dataset)
    if count <= 0 or image_size <= 0:
        raise ValueError("Image count and image size must be positive")
    images = sorted((dataset / "images").glob("*.jpg"))
    if len(images) < count:
        raise ValueError(f"Requested {count} images but found {len(images)}")
    selected = sorted(random.Random(seed).sample(images, count))
    classes = ["person", "car", "truck", "bus", "motorcycle"]
    totals = {name: {"true_positive": 0, "false_positive": 0, "false_negative": 0, "ignored_predictions": 0} for name in classes}
    widths = defaultdict(list)
    results = []
    process = psutil.Process()
    sampled_rss = process.memory_info().rss
    started = time.perf_counter()
    for image_path in selected:
        annotation_path = dataset / "annotations" / f"{image_path.stem}.txt"
        if not annotation_path.is_file():
            raise ValueError(f"Missing annotation: {annotation_path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot decode image: {image_path}")
        height, width = image.shape[:2]
        records = read_annotations(annotation_path)
        inference_start = time.perf_counter()
        predictions = detector.detect_raw(image)
        inference_seconds = time.perf_counter() - inference_start
        sampled_rss = max(sampled_rss, process.memory_info().rss)
        counts = evaluate_annotations(records, predictions, classes)
        for name, result in counts.items():
            for key, value in result.items():
                totals[name][key] += value
        scale = min(image_size / width, image_size / height)
        for record in records:
            if record["score"] == 1 and record["object_type"] in classes:
                widths[record["object_type"]].append((record["box"][2] - record["box"][0]) * scale)
        results.append({"image": image_path.name, "image_sha256": sha256_file(image_path),
                        "annotation_sha256": sha256_file(annotation_path), "width": width, "height": height,
                        "inference_seconds": inference_seconds, "counts": counts, "predictions": predictions})
    elapsed = time.perf_counter() - started
    for result in totals.values():
        true_positive = result["true_positive"]
        predicted = true_positive + result["false_positive"]
        actual = true_positive + result["false_negative"]
        result["precision"] = true_positive / predicted if predicted else None
        result["recall"] = true_positive / actual if actual else None
    sizes = {name: {"count": len(values), "median_resized_width_px": statistics.median(values),
                    "min_resized_width_px": min(values), "max_resized_width_px": max(values)} for name, values in widths.items()}
    return {"dataset": str(dataset), "split": "DET train", "seed": seed, "image_count": len(selected),
            "image_size": image_size, "matching_iou": 0.5, "ignore_prediction_area_overlap": 0.5,
            "class_mapping": VISDRONE_CLASSES, "by_class": totals, "object_widths_after_resize": sizes,
            "wall_seconds_including_decode_and_hashing": elapsed, "sampled_rss_bytes": sampled_rss, "images": results,
            "note": "Exploratory raw-detector evaluation on a random DET training subset, not a held-out or official VisDrone score. Person merges categories 1 and 2; categories 3, 5, 7, 8, 11 and ignored/score-zero boxes are unscored. Unmatched predictions overlapping unscored regions by 50% of prediction area are ignored. RSS is sampled between images and can miss peaks. Inference timing includes first-call warmup and excludes model construction."}


def main():
    parser = argparse.ArgumentParser(description="Evaluate raw COCO-trained YOLO detections on a bounded VisDrone DET subset.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--model-kind", choices=("coco", "visdrone"), default="coco")
    parser.add_argument("--inference", choices=("whole", "tiled"), default="whole")
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output parent must exist and output must be new")
    weights = Path(model_path(args.weights))
    if not weights.is_file():
        parser.error("Model weights must already exist locally")
    if args.inference == "tiled" and args.model_kind != "coco":
        parser.error("Tiled evaluation currently supports COCO models only")
    if args.inference == "tiled":
        from backend.pipeline.tiled_detector import TiledYoloDetector
        detector = TiledYoloDetector(str(weights), confidence=args.confidence, image_size=args.imgsz,
                                     tile_size=args.tile_size, overlap=args.overlap)
    elif args.model_kind == "visdrone":
        from backend.pipeline.aerial_detector import VisDroneDetector
        detector = VisDroneDetector(str(weights), confidence=args.confidence, image_size=args.imgsz)
    else:
        detector = YoloDetector(str(weights), confidence=args.confidence, image_size=args.imgsz)
    report = evaluate_det_images(args.dataset, detector, args.count, args.seed, args.imgsz)
    report.update({"model": args.weights, "model_kind": args.model_kind, "inference": args.inference,
                   "model_sha256": sha256_file(weights), "confidence": args.confidence})
    if args.inference == "tiled":
        report["tiling"] = {"tile_size": args.tile_size, "overlap": args.overlap,
                            "merge": "class-aware NMS, IoU 0.5", "whole_frame_included": False}
        report["note"] += " Object width statistics represent hypothetical whole-frame resizing, not per-tile sizes."
    if args.model_kind == "visdrone":
        report["note"] += " This aerial checkpoint is VisDrone-trained; overlap with the evaluated training split is possible. Its model card reports OpenRAIL and references an older Ultralytics release; deployment licensing and reproducibility require separate review."
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(f"Evaluated {report['image_count']} images; report: {args.output}")


if __name__ == "__main__":
    main()