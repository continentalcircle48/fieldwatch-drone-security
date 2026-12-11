import sys

import cv2


def open_video_writer(path, fps, size):
    # Browsers cannot play OpenCV's default MPEG-4 Part 2, so prefer H.264 and fall back only when no encoder exists.
    candidates = [(cv2.CAP_MSMF, "H264")] if sys.platform == "win32" else []
    candidates += [(cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_FFMPEG, "mp4v")]
    for api, code in candidates:
        writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer, "mp4v" if code == "mp4v" else "h264"
        writer.release()
    raise ValueError("Could not open an MP4 video encoder")
