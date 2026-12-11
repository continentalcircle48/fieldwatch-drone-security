from collections import defaultdict

import numpy as np

from backend.evaluate import box_iou

SCORED = ("person", "car", "truck", "bus")
VEHICLES = {"car", "truck", "bus"}


def _overlaps(box, regions, threshold):
    area = (box[2] - box[0]) * (box[3] - box[1])
    return any(max(0, min(box[2], region[2]) - max(box[0], region[0])) * max(0, min(box[3], region[3]) - max(box[1], region[1])) / area >= threshold
               for region in regions)


def label_frame(records, predictions, iou_threshold=0.5, ignore_overlap=0.5):
    """Greedy, confidence-ordered, class-aware matching (same rules as backend.visdrone.evaluate_annotations), plus a cause per error."""
    relevant = [record for record in records if record["score"] == 1 and record["object_type"] in SCORED]
    ignored = [record["box"] for record in records if record["score"] == 0 or record["object_type"] not in SCORED]
    unmatched = set(range(len(relevant)))
    outcomes = []
    for prediction in sorted(predictions, key=lambda item: item["confidence"], reverse=True):
        name, box = prediction["object_type"], prediction["box"]
        if name not in SCORED:
            outcomes.append((prediction, "unscored", None))
            continue
        candidates = [(box_iou(box, relevant[index]["box"]), index) for index in sorted(unmatched) if relevant[index]["object_type"] == name]
        overlap, index = max(candidates, default=(0, None), key=lambda candidate: candidate[0])
        if index is not None and overlap >= iou_threshold:
            unmatched.remove(index)
            outcomes.append((prediction, "tp", index))
            continue
        if _overlaps(box, ignored, ignore_overlap):
            outcomes.append((prediction, "ignored", None))
            continue
        overlaps = [(box_iou(box, item["box"]), item) for item in relevant]
        if any(value >= iou_threshold and item["object_type"] != name for value, item in overlaps):
            cause = "wrong_class"
        elif any(value >= iou_threshold for value, item in overlaps):
            cause = "duplicate"
        elif any(value >= 0.1 and item["object_type"] == name for value, item in overlaps):
            cause = "poor_box"
        else:
            cause = "background"
        outcomes.append((prediction, f"fp:{cause}", None))
    misses = []
    for index in sorted(unmatched):
        item = relevant[index]
        width = item["box"][2] - item["box"][0]
        if any(box_iou(prediction["box"], item["box"]) >= iou_threshold and prediction["object_type"] != item["object_type"]
               for prediction, _, _ in outcomes):
            cause = "detected_as_other_class"
        elif item.get("occlusion", 0) >= 2:
            cause = "heavily_occluded"
        elif width < 16:
            cause = "tiny_under_16px"
        else:
            cause = "missed"
        misses.append((item, cause))
    return outcomes, misses, relevant


def empty_counts():
    return {name: {"true_positive": 0, "false_positive": 0, "false_negative": 0, "ignored_predictions": 0,
                   "false_positive_causes": defaultdict(int), "miss_causes": defaultdict(int)} for name in SCORED}


def add_frame(counts, outcomes, misses):
    for prediction, outcome, _ in outcomes:
        name = prediction["object_type"]
        if name not in counts:
            continue
        if outcome == "tp":
            counts[name]["true_positive"] += 1
        elif outcome == "ignored":
            counts[name]["ignored_predictions"] += 1
        elif outcome.startswith("fp:"):
            counts[name]["false_positive"] += 1
            counts[name]["false_positive_causes"][outcome[3:]] += 1
    for item, cause in misses:
        counts[item["object_type"]]["false_negative"] += 1
        counts[item["object_type"]]["miss_causes"][cause] += 1


def finish(counts):
    result, total = {}, {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    for name, item in counts.items():
        tp, fp, fn = item["true_positive"], item["false_positive"], item["false_negative"]
        for key in total:
            total[key] += item[key]
        result[name] = {**{key: value for key, value in item.items() if not key.endswith("causes")},
                        "precision": round(tp / (tp + fp), 4) if tp + fp else None, "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None,
                        "false_positive_causes": dict(item["false_positive_causes"]), "miss_causes": dict(item["miss_causes"])}
    tp, fp, fn = total["true_positive"], total["false_positive"], total["false_negative"]
    result["all"] = {**total, "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                     "recall": round(tp / (tp + fn), 4) if tp + fn else None, "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None}
    return result


def sweep_thresholds(frame_pairs, grid=None):
    """Exact per-class threshold sweep: greedy matching in confidence order makes each prediction's label independent of lower-confidence ones."""
    grid = grid or [round(value, 3) for value in np.arange(0.05, 0.951, 0.025)]
    scores = {name: [] for name in SCORED}
    totals = {name: 0 for name in SCORED}
    for records, predictions in frame_pairs:
        outcomes, _, relevant = label_frame(records, predictions)
        for item in relevant:
            totals[item["object_type"]] += 1
        for prediction, outcome, _ in outcomes:
            if prediction["object_type"] in scores and outcome != "ignored" and outcome != "unscored":
                scores[prediction["object_type"]].append((prediction["confidence"], outcome == "tp"))
    curves = {}
    for name in SCORED:
        values = np.asarray(scores[name], dtype=float).reshape(-1, 2)
        rows = []
        for threshold in grid:
            kept = values[values[:, 0] >= threshold]
            tp = int(kept[:, 1].sum())
            fp = len(kept) - tp
            fn = totals[name] - tp
            rows.append({"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0})
        curves[name] = {"ground_truth": totals[name], "rows": rows, "best": max(rows, key=lambda row: (row["f1"], row["threshold"]))}
    return curves


def apply_thresholds(predictions, thresholds, van_as_car=False):
    kept = []
    for item in predictions:
        name = "car" if van_as_car and item["object_type"] == "van" else item["object_type"]
        if name in thresholds and item["confidence"] >= thresholds[name]:
            kept.append({**item, "object_type": name})
    return kept


def class_nms(predictions, iou_threshold=0.6):
    kept = []
    for item in sorted(predictions, key=lambda value: value["confidence"], reverse=True):
        if all(other["object_type"] != item["object_type"] or box_iou(other["box"], item["box"]) < iou_threshold for other in kept):
            kept.append(item)
    return kept


def vehicle_nms(predictions, iou_threshold=0.7):
    # One physical vehicle often receives near-identical car/truck/bus boxes; keep the most confident label only.
    kept = []
    for item in sorted(predictions, key=lambda value: value["confidence"], reverse=True):
        if item["object_type"] in VEHICLES and any(other["object_type"] in VEHICLES and box_iou(other["box"], item["box"]) >= iou_threshold for other in kept):
            continue
        kept.append(item)
    return kept


def make_tracker(pipeline_default=False, match_thresh=0.8, track_buffer=6, fuse_score=True):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    if pipeline_default:
        from ultralytics.utils import YAML
        from ultralytics.utils.checks import check_yaml
        return BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
    # Thresholds are applied before tracking, so ByteTrack only associates; track_buffer counts samples, not video frames.
    return BYTETracker(IterableSimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.0, track_low_thresh=0.0,
                                               new_track_thresh=0.0, track_buffer=track_buffer, match_thresh=match_thresh,
                                               fuse_score=fuse_score))


def compensate_camera_motion(tracks, warp):
    """Move ByteTrack Kalman states (x, y, aspect, height, vx, vy, va, vh) into the current frame's coordinates."""
    rotation = np.asarray(warp, dtype=np.float64)[:, :2]
    translation = np.asarray(warp, dtype=np.float64)[:, 2]
    scale = float(np.hypot(rotation[0, 0], rotation[1, 0]))
    for track in tracks:
        if track.mean is None:
            continue
        mean = track.mean.copy()
        mean[:2] = rotation @ mean[:2] + translation
        mean[4:6] = rotation @ mean[4:6]
        mean[3] *= scale
        mean[7] *= scale
        track.mean = mean


def track_sequence(frames, class_ids, pipeline_default=False, warps=None, **association):
    """Assign track IDs to per-frame detections, keeping original boxes.

    By default every detection is kept (identity only). pipeline_default reproduces the live pipeline: default
    ByteTrack thresholds and confirmed tracks only, which drops first sightings and one-frame objects.
    warps (one 2x3 previous-to-current matrix or None per frame) compensates drone motion between samples.
    """
    from ultralytics.engine.results import Boxes

    tracker = make_tracker(pipeline_default, **association)
    tracked = []
    for position, frame in enumerate(frames):
        if warps and warps[position] is not None:
            compensate_camera_motion(tracker.tracked_stracks + tracker.lost_stracks, warps[position])
        detections = frame["detections"]
        values = [[*item["box"], max(item["confidence"], 1e-3), class_ids[item["object_type"]]] for item in detections]
        rows = tracker.update(Boxes(np.asarray(values, dtype=np.float32).reshape(-1, 6), (frame["height"], frame["width"])))
        if pipeline_default:
            tracked.append([{**detections[int(row[7])], "track_id": int(row[4])} for row in rows])
            continue
        # ByteTrack only reports confirmed tracks; offline we also keep first sightings and never drop a detection.
        ids = {int(track.idx): int(track.track_id) for track in tracker.tracked_stracks if track.frame_id == tracker.frame_id}
        tracked.append([{**item, "track_id": ids.get(index)} for index, item in enumerate(detections)])
    return tracked


def refine_tracks(tracked, min_length=1, vote=True):
    """Drop tracks seen in fewer than min_length samples and give each track its confidence-weighted majority class."""
    lengths, votes = defaultdict(int), defaultdict(lambda: defaultdict(float))
    for detections in tracked:
        for item in detections:
            if item["track_id"] is not None:
                lengths[item["track_id"]] += 1
                votes[item["track_id"]][item["object_type"]] += item["confidence"]
    refined = []
    for detections in tracked:
        frame = []
        for item in detections:
            track = item["track_id"]
            if track is not None and lengths[track] < min_length:
                continue
            label = max(votes[track].items(), key=lambda pair: pair[1])[0] if vote and track is not None else item["object_type"]
            frame.append({**item, "object_type": label})
        refined.append(frame)
    return refined
