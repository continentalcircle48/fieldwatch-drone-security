class VideoFrames:
    def __init__(self, path):
        import cv2

        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.fps <= 0:
            self.capture.release()
            raise ValueError("Video does not have a usable frame rate")

    def __iter__(self):
        number = 0
        while True:
            success, image = self.capture.read()
            if not success:
                break
            yield number, round(number * 1000 / self.fps), image
            number += 1

    def close(self):
        self.capture.release()