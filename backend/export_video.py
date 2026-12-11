import argparse
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from backend.paths import run_dir
from backend.pipeline.sampler import VideoFrames
from backend.pipeline.video_writer import open_video_writer


HEADER_HEIGHT = 84
BOX_COLOR = (135, 225, 75)


def format_timestamp(timestamp_ms):
    minutes, remainder = divmod(timestamp_ms, 60000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def fit_text(text, max_width, font_scale, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    while text and cv2.getTextSize(text, font, font_scale, thickness)[0][0] > max_width:
        text = text[:-1]
    return text


def render_frame(image, frame, detections, alerts, max_width=1280):
    source_height, source_width = image.shape[:2]
    scale = min(max_width / source_width, 1.0)
    width = max(2, int(source_width * scale) // 2 * 2)
    height = max(2, int(source_height * scale) // 2 * 2)
    canvas = np.zeros((height + HEADER_HEIGHT, width, 3), dtype=np.uint8)
    canvas[:HEADER_HEIGHT] = (28, 27, 24)
    canvas[HEADER_HEIGHT:] = cv2.resize(image, (width, height))
    scale_x = width / source_width
    scale_y = height / source_height
    for detection in detections:
        x1 = max(0, min(width - 1, round(detection["x1"] * scale_x)))
        y1 = max(0, min(height - 1, round(detection["y1"] * scale_y))) + HEADER_HEIGHT
        x2 = max(0, min(width - 1, round(detection["x2"] * scale_x)))
        y2 = max(0, min(height - 1, round(detection["y2"] * scale_y))) + HEADER_HEIGHT
        if x2 <= x1 or y2 <= y1:
            continue
        entity_id = detection["entity_id"]
        track_id = detection["track_id"]
        identity = f"E{entity_id}" if entity_id is not None else f"T{track_id}" if track_id is not None else "untracked"
        label = f"{detection['object_type']} {identity} {detection['confidence']:.2f}"
        label = fit_text(label, width - 8, 0.5, 1)
        label_width, label_height = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        label_x = min(x1, width - label_width - 6)
        label_y = max(HEADER_HEIGHT + label_height + 6, y1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.rectangle(canvas, (label_x, label_y - label_height - 6),
                      (label_x + label_width + 6, label_y + 3), BOX_COLOR, -1)
        cv2.putText(canvas, label, (label_x + 3, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 25, 20), 1, cv2.LINE_AA)
    heading = f"{format_timestamp(frame['timestamp_ms'])}  |  ANALYZED FRAME {frame['frame_number']}"
    cv2.putText(canvas, fit_text(heading, width - 24, 0.6, 1), (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (238, 238, 238), 1, cv2.LINE_AA)
    detail = f"{len(detections)} detections  |  E = provisional entity, T = track  |  sample held until next frame"
    cv2.putText(canvas, fit_text(detail, width - 24, 0.48, 1), (12, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA)
    alert_text = f"ALERT: {alerts[0]['message']}" if alerts else "No alert on this analyzed frame"
    if len(alerts) > 1:
        alert_text += f" (+{len(alerts) - 1} more in report)"
    cv2.putText(canvas, fit_text(alert_text, width - 24, 0.48, 1), (12, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (70, 165, 255) if alerts else (160, 160, 160), 1, cv2.LINE_AA)
    return canvas


def load_analysis(database, video_id):
    database = Path(database).resolve()
    if not database.is_file():
        raise ValueError("Analysis database does not exist")
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        video = connection.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        if video is None:
            raise ValueError("Video ID not found in analysis database")
        frames = [dict(row) for row in connection.execute("SELECT * FROM frames WHERE video_id = ? ORDER BY frame_number", (video_id,))]
        analyzed = {row["id"]: row for row in frames if row["analyzed"]}
        if not analyzed:
            raise ValueError("No analyzed frames found")
        detections = defaultdict(list)
        alerts = defaultdict(list)
        for row in connection.execute("SELECT d.* FROM detections d JOIN frames f ON f.id = d.frame_id WHERE f.video_id = ? ORDER BY d.id", (video_id,)):
            detections[row["frame_id"]].append(dict(row))
        for row in connection.execute("SELECT a.* FROM alerts a JOIN frames f ON f.id = a.frame_id WHERE f.video_id = ? ORDER BY a.id", (video_id,)):
            alerts[row["frame_id"]].append(dict(row))
        events = [dict(row) for row in connection.execute(
            "SELECT e.*, f.frame_number, f.timestamp_ms FROM events e JOIN frames f ON f.id = e.frame_id WHERE f.video_id = ? ORDER BY f.frame_number, e.id", (video_id,))]
        return dict(video), frames, detections, alerts, events
    finally:
        connection.close()


def missing_sample_frame(width, height, timestamp_ms):
    canvas = np.zeros((height + HEADER_HEIGHT, width, 3), dtype=np.uint8)
    canvas[:HEADER_HEIGHT] = (28, 27, 24)
    text = f"{format_timestamp(timestamp_ms)}  |  NO RECENT ANALYZED FRAME"
    cv2.putText(canvas, fit_text(text, width - 24, 0.6, 1), (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (238, 238, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, fit_text("No matching detection data is shown", width - 24, 0.48, 1), (12, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA)
    return canvas


def validate_encoded_video(path, expected_frames, expected_fps, expected_size):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Encoded video cannot be opened")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if (width, height) != expected_size or abs(fps - expected_fps) > 0.01:
            raise ValueError("Encoded video dimensions or frame rate do not match")
        decoded = 0
        while capture.read()[0]:
            decoded += 1
        if decoded != expected_frames:
            raise ValueError("Encoded video frame count does not match")
    finally:
        capture.release()


def export_video(database, video_id, output, report, max_width=1280, max_hold_ms=500):
    database = Path(database).resolve()
    output = Path(output).resolve()
    report = Path(report).resolve()
    if max_width < 320 or max_hold_ms < 0:
        raise ValueError("Output width must be at least 320 and hold time must not be negative")
    if output.suffix.lower() != ".mp4" or report.suffix.lower() != ".json":
        raise ValueError("Output must be an MP4 and the report must be JSON")
    if output == report or output == database or report == database:
        raise ValueError("Output paths must be different from the database and each other")
    for path in (output, report):
        if not path.parent.is_dir() or path.exists():
            raise ValueError(f"Output parent must exist and output must not already exist: {path}")
    video, frames, detections, alerts, events = load_analysis(database, video_id)
    source = Path(video["source_path"]).resolve()
    if output == source or report == source:
        raise ValueError("Output paths must not overwrite the source video")
    if not source.is_file():
        raise ValueError("Original video file is unavailable")
    if [frame["frame_number"] for frame in frames] != list(range(len(frames))):
        raise ValueError("Indexed frame numbers must be contiguous and start at zero")

    temporary_video = None
    temporary_report = None
    created = []
    source_frames = None
    writer = None
    codec = None
    try:
        source_frames = VideoFrames(source)
        if abs(source_frames.fps - video["fps"]) > 0.001 or source_frames.frame_count != len(frames):
            raise ValueError("Source video metadata does not match the indexed video")
        analyzed = {frame["frame_number"]: frame for frame in frames if frame["analyzed"]}
        counts = Counter(detection["object_type"] for rows in detections.values() for detection in rows)
        fd, temporary_video_name = tempfile.mkstemp(suffix=".mp4", dir=output.parent)
        os.close(fd)
        temporary_video = Path(temporary_video_name)
        frame_count = 0
        held_frame = None
        held_at = None
        output_width = None
        output_height = None
        for number, timestamp_ms, image in source_frames:
            if number >= len(frames):
                raise ValueError("Video has more decoded frames than the index")
            frame = analyzed.get(number)
            if frame is not None:
                held_frame = render_frame(image, frame, detections.get(frame["id"], []), alerts.get(frame["id"], []), max_width)
                held_at = frame["timestamp_ms"]
            if writer is None:
                source_height, source_width = image.shape[:2]
                scale = min(max_width / source_width, 1.0)
                output_width = max(2, int(source_width * scale) // 2 * 2)
                output_height = max(2, int(source_height * scale) // 2 * 2)
                writer, codec = open_video_writer(temporary_video, source_frames.fps, (output_width, output_height + HEADER_HEIGHT))
            if held_frame is None or timestamp_ms - held_at > max_hold_ms:
                output_frame = missing_sample_frame(output_width, output_height, timestamp_ms)
            else:
                output_frame = held_frame
            writer.write(output_frame)
            frame_count += 1
        if frame_count != len(frames):
            raise ValueError("Decoded frame count does not match the index")
        writer.release()
        writer = None
        source_frames.close()
        source_frames = None
        validate_encoded_video(temporary_video, frame_count, video["fps"], (output_width, output_height + HEADER_HEIGHT))

        report_data = {
            "video_id": video_id, "source_video": str(source), "source_fps": video["fps"],
            "indexed_frames": len(frames), "analyzed_frames": len(analyzed), "output_frames": frame_count,
            "output_fps": video["fps"], "output_width": output_width, "output_height": output_height + HEADER_HEIGHT, "codec": codec,
            "detections_by_class": dict(counts), "event_count": len(events),
            "alert_count": sum(len(rows) for rows in alerts.values()), "events": events,
            "alerts": [{**alert, "frame_number": frame["frame_number"], "timestamp_ms": frame["timestamp_ms"]}
                       for frame in frames for alert in alerts.get(frame["id"], [])],
            "note": "Counts are observations, not verified unique objects. Entity IDs are provisional. Telemetry and scenario time are simulated. Sample images are held for at most the configured duration; the export has no audio.",
            "max_hold_ms": max_hold_ms,
        }
        fd, temporary_report_name = tempfile.mkstemp(suffix=".json", dir=report.parent)
        temporary_report = Path(temporary_report_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report_data, handle, indent=2)
            handle.write("\n")
        os.link(temporary_video, output)
        created.append(output)
        os.link(temporary_report, report)
        created.append(report)
        return report_data
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.release()
        if source_frames is not None:
            source_frames.close()
        if temporary_video is not None:
            temporary_video.unlink(missing_ok=True)
        if temporary_report is not None:
            temporary_report.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Export a silent video with stored detections and a JSON summary.")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--database", type=Path, help="Default: data/outputs/runs/<video-id>/analysis.db")
    parser.add_argument("--output", type=Path, help="Default: data/outputs/runs/<video-id>/annotated.mp4")
    parser.add_argument("--report", type=Path, help="Default: data/outputs/runs/<video-id>/report.json")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--max-hold-ms", type=int, default=500)
    args = parser.parse_args()
    try:
        folder = run_dir(args.video_id)
    except ValueError as error:
        parser.error(str(error))
    database = args.database or folder / "analysis.db"
    output = args.output or folder / "annotated.mp4"
    report = args.report or folder / "report.json"
    result = export_video(database, args.video_id, output, report, args.width, args.max_hold_ms)
    print(f"Exported {result['output_frames']} frames to {output}; report: {report}")


if __name__ == "__main__":
    main()