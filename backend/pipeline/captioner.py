import argparse
import base64
from pathlib import Path

from backend.paths import run_database
from backend.store.index import FrameIndex

FALLBACK_CAPTION = "Caption unavailable: the vision model did not respond. Detections, events and alerts are unaffected."


def describe_image(client, model, jpeg_bytes):
    image = base64.b64encode(jpeg_bytes).decode("ascii")
    response = client.responses.create(
        model=model,
        max_output_tokens=150,
        input=[{"role": "user", "content": [
            {"type": "input_text", "text": "Describe only visible people, vehicles, and their actions in this single frame. Do not infer identity, intent, or details that are not clearly visible. State uncertainty."},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"},
        ]}],
    )
    caption = response.output_text.strip()
    if not caption:
        raise ValueError("The model returned an empty caption")
    return caption


def safe_caption(client, model, jpeg_bytes):
    """Return (caption, None), or (None, error name) when the model service fails, so a run never crashes."""
    try:
        return describe_image(client, model, jpeg_bytes), None
    except Exception as error:  # Any SDK, network, quota or content-filter failure falls back.
        return None, type(error).__name__


def main():
    parser = argparse.ArgumentParser(description="Caption selected first-observation frames using a vision model. This makes paid API calls.")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--model", required=True, help="A vision-capable model available to your API account")
    parser.add_argument("--limit", type=int, required=True, help="Maximum number of API requests")
    parser.add_argument("--database", type=Path, help="Default: data/outputs/runs/<video-id>/analysis.db")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        args.database = args.database or run_database(args.video_id)
    except ValueError as error:
        parser.error(str(error))
    if not args.database.is_file():
        parser.error(f"Database does not exist: {args.database}")

    import cv2

    try:
        from openai import OpenAI
        client = OpenAI(timeout=60, max_retries=0)
    except Exception as error:
        print(f"{FALLBACK_CAPTION} ({type(error).__name__}: install openai and set OPENAI_API_KEY, plus OPENAI_BASE_URL for Azure)")
        return

    index = FrameIndex(args.database)
    capture = None
    try:
        video = index.connection.execute("SELECT source_path FROM videos WHERE id = ?", (args.video_id,)).fetchone()
        if video is None:
            parser.error("Video ID not found")
        rows = index.connection.execute(
            "SELECT DISTINCT f.id, f.frame_number FROM frames f JOIN events e ON e.frame_id = f.id "
            "WHERE f.video_id = ? AND f.caption IS NULL ORDER BY f.frame_number LIMIT ?",
            (args.video_id, args.limit),
        ).fetchall()
        if not rows:
            print("No uncaptioned event frames found.")
            return
        capture = cv2.VideoCapture(video["source_path"])
        if not capture.isOpened():
            raise ValueError("Original video is unavailable")
        captioned = 0
        for row in rows:
            capture.set(cv2.CAP_PROP_POS_FRAMES, row["frame_number"])
            success, frame = capture.read()
            if not success:
                raise ValueError(f"Cannot decode frame {row['frame_number']}")
            encoded, jpeg = cv2.imencode(".jpg", frame)
            if not encoded:
                raise ValueError(f"Cannot encode frame {row['frame_number']}")
            caption, failure = safe_caption(client, args.model, jpeg.tobytes())
            if caption is None:
                # Leave the caption empty so the dashboard keeps its own description and a later run can retry.
                print(f"Frame {row['frame_number']}: {FALLBACK_CAPTION} ({failure})")
                continue
            with index.connection:
                index.connection.execute("UPDATE frames SET caption = ? WHERE id = ?", (caption, row["id"]))
            captioned += 1
            print(f"Frame {row['frame_number']}: {caption}")
        print(f"Captioned {captioned} of {len(rows)} frames.")
    finally:
        if capture is not None:
            capture.release()
        index.close()


if __name__ == "__main__":
    main()