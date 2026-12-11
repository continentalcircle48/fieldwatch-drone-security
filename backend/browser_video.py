import argparse
import os
import tempfile
from pathlib import Path

import cv2

from backend.export_video import validate_encoded_video
from backend.pipeline.video_writer import open_video_writer


def transcode(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".mp4" or output == source:
        raise ValueError("Output must be a different MP4 file")
    if not source.is_file() or not output.parent.is_dir() or output.exists():
        raise ValueError("Source must exist, the output parent must exist, and the output must not already exist")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("Source video cannot be opened")
    fps = capture.get(cv2.CAP_PROP_FPS)
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fd, name = tempfile.mkstemp(suffix=".mp4", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    writer = None
    try:
        writer, codec = open_video_writer(temporary, fps, size)
        if codec != "h264":
            raise ValueError("No H.264 encoder is available on this machine")
        frames = 0
        while True:
            success, image = capture.read()
            if not success:
                break
            writer.write(image)
            frames += 1
        writer.release()
        writer = None
        validate_encoded_video(temporary, frames, fps, size)
        os.link(temporary, output)
        return {"frames": frames, "fps": fps, "width": size[0], "height": size[1], "codec": codec}
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Re-encode a video frame-for-frame to browser-playable H.264 without overwriting.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = transcode(args.source, args.output)
    except ValueError as error:
        parser.error(str(error))
    print(f"Wrote {result['frames']} {result['codec']} frames ({result['width']}x{result['height']} @ {result['fps']:.3f} fps) to {args.output}")


if __name__ == "__main__":
    main()
