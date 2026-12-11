class YoloDetector:
    def __init__(self, weights="yolo11n.pt", confidence=0.25, image_size=640):
        if image_size <= 0 or image_size % 32:
            raise ValueError("Inference image size must be a positive multiple of 32")
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be greater than zero and at most one")
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.confidence = confidence
        self.image_size = image_size

    def detect(self, image):
        result = self.model.track(image, persist=True, tracker="bytetrack.yaml", conf=self.confidence,
                      imgsz=self.image_size, classes=[0, 2, 3, 5, 7], verbose=False)[0]
        return self._detections(result)

    def detect_raw(self, image):
        result = self.model.predict(image, conf=self.confidence, imgsz=self.image_size,
                                    classes=[0, 2, 3, 5, 7], verbose=False)[0]
        return self._detections(result)

    @staticmethod
    def _detections(result):
        detections = []
        for box in result.boxes:
            track_id = int(box.id.item()) if box.id is not None else None
            detections.append({"object_type": result.names[int(box.cls.item())], "track_id": track_id,
                               "confidence": float(box.conf.item()), "box": box.xyxy[0].tolist()})
        return detections