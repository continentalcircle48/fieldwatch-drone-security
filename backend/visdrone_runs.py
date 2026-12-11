import argparse
import json
import math
import os
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from backend.analysis import build_report
from backend.export_video import validate_encoded_video
from backend.paths import VIDEOS_DIR, run_dir
from backend.pipeline import camera_motion
from backend.pipeline.postprocess import label_frame
from backend.pipeline.telemetry import simulated_telemetry
from backend.pipeline.video_writer import open_video_writer
from backend.rules.engine import RuleEngine
from backend.store.index import FrameIndex
from backend.visdrone_suite import BASELINE, DEV, FINAL, SEQUENCES, load_ground_truth, load_motion, predict_frames, score

ASSUMED_FPS = 30
VIDEO_WIDTH = 960
MOVING_BOXES_PER_SECOND = 1.0
BATTERY_START = 76
BATTERY_PER_MINUTE = 2
# Scene names describe what the footage shows; clock times are simulated to match the lighting.
SCENES = {
    "uav0000086_00000_v": ("Basketball courts with a crowd", "2026-01-06T17:10:00+05:30"),
    "uav0000117_02622_v": ("Night intersection with pedestrians", "2026-01-06T21:40:00+05:30"),
    "uav0000137_00458_v": ("Busy crossroads with bikes and cars", "2026-01-06T08:30:00+05:30"),
    "uav0000182_00000_v": ("Shopping street from above", "2026-01-06T10:05:00+05:30"),
    "uav0000268_05773_v": ("Highway approach (4K)", "2026-01-06T07:15:00+05:30"),
    "uav0000305_00000_v": ("Top-down road junction", "2026-01-06T12:20:00+05:30"),
    "uav0000339_00001_v": ("Arterial road at sunset", "2026-01-06T18:05:00+05:30"),
}
RULES = {"night_start_hour": 22, "night_end_hour": 6, "loiter_seconds": 600, "max_observation_gap_seconds": 2,
         "low_battery_percent": 20, "crowd_threshold": 25}


def run_id_for(sequence):
    return f"VisDrone-{sequence.removesuffix('_v')}_verified"


def write_video(images, output):
    first = cv2.imread(str(images[0]))
    size = (VIDEO_WIDTH, round(first.shape[0] * VIDEO_WIDTH / first.shape[1] / 2) * 2)
    if output.exists():
        validate_encoded_video(output, len(images), ASSUMED_FPS, size)
        return
    fd, name = tempfile.mkstemp(suffix=".mp4", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    writer = None
    try:
        writer, codec = open_video_writer(temporary, ASSUMED_FPS, size)
        if codec != "h264":
            raise ValueError("H.264 encoding is required for browser playback")
        for path in images:
            writer.write(cv2.resize(cv2.imread(str(path)), size, interpolation=cv2.INTER_AREA))
        writer.release()
        writer = None
        validate_encoded_video(temporary, len(images), ASSUMED_FPS, size)
        os.link(temporary, output)
    finally:
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


def clock(milliseconds):
    seconds = int(milliseconds // 1000)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def plural(count, name):
    return f"{count} {name if count == 1 else 'people' if name == 'person' else name + 's'}"


def activity_for(item, previous, warp, seconds):
    if previous is None or warp is None:
        return None
    center = ((item["box"][0] + item["box"][2]) / 2, (item["box"][1] + item["box"][3]) / 2)
    expected = camera_motion.expected_position(warp, previous)
    dx, dy = center[0] - expected[0], center[1] - expected[1]
    size = max(item["box"][2] - item["box"][0], item["box"][3] - item["box"][1])
    if math.hypot(dx, dy) / size / seconds < MOVING_BOXES_PER_SECOND:
        return "stationary"
    if abs(dx) >= abs(dy):
        return "moving right" if dx > 0 else "moving left"
    return "moving down-frame" if dy > 0 else "moving up-frame"


def build_run(dataset, sequence, stride, config=FINAL):
    run_id = run_id_for(sequence)
    folder = run_dir(run_id)
    if (folder / "analysis.db").exists():
        raise ValueError(f"Run {run_id} already exists; delete its folder to rebuild")
    images = sorted((dataset / "sequences" / sequence).glob("*.jpg"))
    video = VIDEOS_DIR / f"VisDrone-{sequence}-{ASSUMED_FPS}fps.mp4"
    write_video(images, video)
    title, start_text = SCENES[sequence]
    start = datetime.fromisoformat(start_text)
    truth = load_ground_truth(dataset, sequence)
    frames = predict_frames(config, sequence, stride)
    # Detections the tracker did not associate this sample still get their own entity ID.
    next_id = 1 + max((item["track_id"] or 0 for frame in frames for item in frame["detections"]), default=0)
    for frame in frames:
        for item in frame["detections"]:
            if item["track_id"] is None:
                item["track_id"], next_id = next_id, next_id + 1
    baseline_frames = predict_frames(BASELINE, sequence, stride)
    seconds = stride / ASSUMED_FPS
    duration_ms = round((len(images) - 1) * 1000 / ASSUMED_FPS)
    folder.mkdir(parents=True, exist_ok=True)
    index = FrameIndex(folder / "analysis.db")
    engine = RuleEngine(RULES)
    tracks = {}
    motion_states = Counter()
    try:
        with index.connection as connection:
            connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", (run_id, str(video), ASSUMED_FPS, start.isoformat()))
            connection.execute("INSERT INTO video_info VALUES (?, ?, ?, ?)",
                               (run_id, frames[0]["width"], frames[0]["height"], f"VisDrone2019-MOT-val/{sequence}"))
            frame_ids = {}
            for number in range(1, len(images) + 1):
                timestamp_ms = round((number - 1) * 1000 / ASSUMED_FPS)
                frame_ids[number] = index.add_frame(run_id, number - 1, timestamp_ms, (start + timedelta(milliseconds=timestamp_ms)).isoformat(), commit=False)
            motion = {row["frame_number"]: row for row in load_motion(sequence, stride)}
            for frame in frames:
                number = frame["frame_number"]
                frame_id, timestamp_ms = frame_ids[number], round((number - 1) * 1000 / ASSUMED_FPS)
                warp, motion_text = motion[number]["warp"], motion[number]["description"]
                motion_states["hovering" if motion_text == "hovering" else "unknown" if motion_text.startswith(("unknown", "start")) else "moving"] += 1

                outcomes, misses, relevant = label_frame(truth[number], frame["detections"])
                verdicts = {id(prediction): outcome for prediction, outcome, _ in outcomes}
                matched = {match for _, outcome, match in outcomes if outcome == "tp"}
                miss_causes = {id(item): cause for item, cause in misses}
                connection.executemany(
                    "INSERT INTO ground_truth (frame_id, object_type, track_id, x1, y1, x2, y2, matched, cause) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(frame_id, item["object_type"], item["track_id"], *item["box"], int(position in matched), miss_causes.get(id(item)))
                     for position, item in enumerate(relevant)])

                rows, new, events, detections = [], [], [], []
                for item in frame["detections"]:
                    track = item["track_id"]
                    state = tracks.get(track)
                    previous = state["center"] if state and state["frame"] == number - stride else None
                    activity = activity_for(item, previous, warp, seconds)
                    label = f"{item['object_type'].capitalize()} E{track}"
                    if state is None:
                        state = tracks[track] = {"first": timestamp_ms, "type": item["object_type"], "label": label, "activity": None, "pending": None}
                        new.append(label)
                        events.append(("first_sighting", item, f"{label} entered view, {clock(timestamp_ms)}."))
                    elif activity and activity != state["activity"]:
                        if state["pending"] == activity or state["activity"] is None:
                            change = "stopped" if activity == "stationary" else f"started {activity}" if state["activity"] == "stationary" else activity
                            if state["activity"] is not None:
                                events.append(("activity", item, f"{label} {change}, {clock(timestamp_ms)}."))
                            state["activity"], state["pending"] = activity, None
                        else:
                            state["pending"] = activity
                    state.update(last=timestamp_ms, frame=number, center=((item["box"][0] + item["box"][2]) / 2, (item["box"][1] + item["box"][3]) / 2))
                    rows.append((frame_id, item["object_type"], track, item["confidence"], *item["box"], None, track, activity, verdicts.get(id(item))))
                    detections.append({"object_type": item["object_type"], "track_id": track, "entity_id": track, "zone": None, "label": label})
                connection.executemany(
                    "INSERT INTO detections (frame_id, object_type, track_id, confidence, x1, y1, x2, y2, zone, entity_id, activity, verdict) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
                connection.execute("UPDATE frames SET analyzed = 1 WHERE id = ?", (frame_id,))
                for event_type, item, message in events:
                    connection.execute("INSERT INTO events (frame_id, object_type, track_id, zone, message, entity_id, event_type) VALUES (?, ?, ?, NULL, ?, ?, ?)",
                                       (frame_id, item["object_type"], item["track_id"], message, item["track_id"], event_type))

                counts = Counter(item["object_type"] for item in frame["detections"])
                moving = Counter(item["object_type"] for item in frame["detections"] if (tracks[item["track_id"]]["activity"] or "").startswith("moving"))
                summary = ", ".join(f"{plural(count, name)}" + (f" ({moving[name]} moving)" if moving[name] else "") for name, count in counts.most_common()) or "No objects detected"
                caption = f"{summary}. " + (f"New in view: {', '.join(new[:6])}{' and more' if len(new) > 6 else ''}. " if new else "") + f"Camera {motion_text}."
                connection.execute("UPDATE frames SET caption = ? WHERE id = ?", (caption, frame_id))
                telemetry = simulated_telemetry(timestamp_ms, duration_ms, BATTERY_START, BATTERY_START - duration_ms / 60000 * BATTERY_PER_MINUTE)
                connection.execute("INSERT INTO telemetry (frame_id, battery_percent, altitude_m, source, location, motion) VALUES (?, ?, ?, ?, ?, ?)",
                                   (frame_id, telemetry["battery_percent"], telemetry["altitude_m"],
                                    "simulated battery/altitude; motion estimated from video", title[0].lower() + title[1:], motion_text))
                for alert in engine.evaluate(timestamp_ms, start + timedelta(milliseconds=timestamp_ms), detections, telemetry):
                    alert["message"] = alert["message"].rstrip(".") + f", {clock(timestamp_ms)}."
                    connection.execute("INSERT INTO alerts (frame_id, type, severity, zone, track_id, first_seen_ms, message, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                       (frame_id, alert["type"], alert["severity"], alert["zone"], alert["track_id"], alert["first_seen_ms"], alert["message"], alert["entity_id"]))
            for track, state in tracks.items():
                connection.execute("INSERT INTO entities (video_id, entity_id, object_type, first_seen_ms, last_seen_ms, visit_count, label) VALUES (?, ?, ?, ?, ?, 1, ?)",
                                   (run_id, track, state["type"], state["first"], state["last"], state["label"]))

        final_score = score([(truth[frame["frame_number"]], frame["detections"]) for frame in frames])
        baseline_score = score([(truth[frame["frame_number"]], frame["detections"]) for frame in baseline_frames])
        split = "development (used to choose settings)" if sequence in DEV else "held-out test"
        scenario = {
            "title": f"VisDrone: {title}", "source": f"VisDrone2019-MOT-val/{sequence}", "rules": RULES,
            "purpose": (f"Real drone footage ({len(images)} frames, {frames[0]['width']}x{frames[0]['height']}) analyzed every {stride}th frame and verified "
                        f"box by box against the dataset's ground truth. This sequence is in the {split} split."),
            "ground_truth_check": {"split": split, "analyzed_frames": len(frames), "final": final_score, "baseline": baseline_score,
                                   "final_config": config, "baseline_config": BASELINE,
                                   "camera_motion_samples": dict(motion_states)},
        }
        report = build_report(index.connection, run_id, scenario)
    finally:
        index.close()
    (folder / "report.json").write_text(json.dumps({"scenario": scenario, "note": "Real VisDrone video verified against ground truth; battery, altitude and clock are simulated.", "analysis": report}, indent=2, default=dict) + "\n", encoding="utf-8")
    return run_id, final_score["all"], baseline_score["all"]


def main():
    parser = argparse.ArgumentParser(description="Build dashboard runs for the VisDrone MOT validation sequences, verified against ground truth.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sequences", nargs="+", default=list(SEQUENCES))
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args()
    for sequence in args.sequences:
        run_id, final, baseline = build_run(args.dataset, sequence, args.stride)
        print(f"{run_id}: F1 {baseline['f1']} -> {final['f1']} (P {final['precision']}, R {final['recall']})", flush=True)


if __name__ == "__main__":
    main()
