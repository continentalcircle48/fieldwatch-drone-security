import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from backend.paths import BENCHMARKS_DIR, model_path, safe_stem
from backend.pipeline.detector import YoloDetector
from backend.pipeline.sampler import VideoFrames


def benchmark(frames, detector, sample_ms=200, limit_ms=None, clock=time.perf_counter):
    if sample_ms <= 0 or (limit_ms is not None and limit_ms <= 0):
        raise ValueError("Intervals must be positive")
    started = clock()
    total_inference = 0.0
    sampled = 0
    decoded = 0
    next_sample = 0
    detections_by_class = defaultdict(int)
    tracks_by_class = defaultdict(set)
    for number, timestamp_ms, image in frames:
        if limit_ms is not None and timestamp_ms >= limit_ms:
            break
        decoded += 1
        if timestamp_ms < next_sample:
            continue
        next_sample = timestamp_ms + sample_ms
        inference_start = clock()
        detections = detector.detect(image)
        total_inference += clock() - inference_start
        sampled += 1
        for detection in detections:
            object_type = detection["object_type"]
            detections_by_class[object_type] += 1
            if detection.get("track_id") is not None:
                tracks_by_class[object_type].add(detection["track_id"])
    elapsed = clock() - started
    if not decoded:
        raise ValueError("No decodable frames in the selected interval")
    return {
        "decoded_frames": decoded,
        "sampled_frames": sampled,
        "wall_seconds_including_decode": elapsed,
        "tracking_call_seconds": total_inference,
        "tracking_call_ms_per_sample": 1000 * total_inference / sampled,
        "sampled_frames_per_wall_second": sampled / elapsed if elapsed else None,
        "detections_by_class": dict(detections_by_class),
        "unique_track_ids_by_class": {name: len(ids) for name, ids in tracks_by_class.items()},
        "false_positives": None,
        "ground_truth_object_count": None,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare tracker runtimes on the same local video. Model weights may be downloaded.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11m.pt", "yolov8n.pt", "yolov8m.pt"])
    parser.add_argument("--sample-ms", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size, a multiple of 32")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detector confidence threshold (default: 0.25)")
    parser.add_argument("--limit-seconds", type=float, required=True)
    parser.add_argument("--output", type=Path, help="Default: data/outputs/benchmarks/<video-filename>_<imgsz>_<timestamp>.json")
    args = parser.parse_args()
    if args.limit_seconds <= 0 or args.sample_ms <= 0:
        parser.error("--limit-seconds and --sample-ms must be positive")
    if args.output is None:
        BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
        args.output = BENCHMARKS_DIR / f"{safe_stem(args.video)}_{args.imgsz}_{datetime.now():%Y%m%d-%H%M%S}.json"
    if not args.output.parent.is_dir() or args.output.exists():
        parser.error("--output requires an existing parent directory and a new filename")
    results = []
    for weights in args.models:
        detector = YoloDetector(model_path(weights), confidence=args.confidence, image_size=args.imgsz)
        frames = VideoFrames(args.video)
        try:
            result = benchmark(frames, detector, args.sample_ms, round(args.limit_seconds * 1000))
            results.append({"model": weights, **result})
        finally:
            frames.close()
    report = json.dumps({"video": str(args.video), "sample_ms": args.sample_ms, "image_size": args.imgsz, "confidence": args.confidence, "limit_seconds": args.limit_seconds,
                         "results": results, "note": "Counts are not accuracy or fragmentation estimates; annotate ground truth and review detections separately."}, indent=2)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(report + "\n")
    print(report)
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()