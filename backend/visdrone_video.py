import argparse
import json
import os
import tempfile
from pathlib import Path

import cv2

from backend.evaluate import sha256_file
from backend.export_video import validate_encoded_video
from backend.pipeline.video_writer import open_video_writer


def convert_sequence(sequence_dir, output, report, frame_count, fps):
    sequence_dir = Path(sequence_dir).resolve()
    output = Path(output).resolve()
    report = Path(report).resolve()
    if frame_count <= 0 or not 0 < fps <= 120:
        raise ValueError("Frame count must be positive and assumed FPS must be in (0, 120]")
    if output == report or output.suffix.lower() != ".mp4" or report.suffix.lower() != ".json":
        raise ValueError("Output must be an MP4 and the report must be a separate JSON file")
    for path in (output, report):
        if not path.parent.is_dir() or path.exists():
            raise ValueError(f"Output parent must exist and output must not already exist: {path}")
    frames = [sequence_dir / f"{number:07d}.jpg" for number in range(1, frame_count + 1)]
    if any(not frame.is_file() for frame in frames):
        raise ValueError("All requested one-based source frames must exist")
    temporary_video = None
    temporary_report = None
    writer = None
    created = []
    try:
        first = cv2.imread(str(frames[0]))
        if first is None:
            raise ValueError("Cannot decode the first source frame")
        height, width = first.shape[:2]
        if width % 2 or height % 2:
            raise ValueError("Source dimensions must be even for MP4 encoding")
        fd, name = tempfile.mkstemp(suffix=".mp4", dir=output.parent)
        os.close(fd)
        temporary_video = Path(name)
        writer, codec = open_video_writer(temporary_video, fps, (width, height))
        mapping = []
        for index, frame_path in enumerate(frames):
            image = first if index == 0 else cv2.imread(str(frame_path))
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"Cannot decode frame with consistent dimensions: {frame_path}")
            writer.write(image)
            mapping.append({"video_frame": index, "source_frame": index + 1,
                            "source_file": frame_path.name, "sha256": sha256_file(frame_path)})
        writer.release()
        writer = None
        validate_encoded_video(temporary_video, frame_count, fps, (width, height))
        metadata = {"sequence": sequence_dir.name, "frame_count": frame_count, "assumed_fps": fps,
                "video_sha256": sha256_file(temporary_video),
                    "width": width, "height": height, "codec": codec, "frames": mapping,
                    "note": f"FPS is assumed for playback, not verified acquisition timing. {codec.upper()} encoding is lossy; benchmark metrics use the original images."}
        fd, name = tempfile.mkstemp(suffix=".json", dir=report.parent)
        temporary_report = Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
            handle.write("\n")
        os.link(temporary_video, output)
        created.append(output)
        os.link(temporary_report, report)
        created.append(report)
        return metadata
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.release()
        if temporary_video is not None:
            temporary_video.unlink(missing_ok=True)
        if temporary_report is not None:
            temporary_report.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Convert consecutive one-based VisDrone MOT images into a review video.")
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--fps", type=float, required=True, help="Assumed playback FPS")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = convert_sequence(args.sequence, args.output, args.report, args.frames, args.fps)
    print(f"Converted {result['frame_count']} frames to {args.output}; mapping: {args.report}")


if __name__ == "__main__":
    main()