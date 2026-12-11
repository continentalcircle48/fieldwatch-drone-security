import cv2


class TiledYoloDetector:
    def __init__(self, weights, confidence=0.25, image_size=1280, tile_size=640, overlap=0.2):
        if image_size <= 0 or image_size % 32 or tile_size <= 0:
            raise ValueError("Image size must be a positive multiple of 32 and tile size must be positive")
        if not 0 < confidence <= 1 or not 0 <= overlap < 1:
            raise ValueError("Confidence must be in (0, 1] and tile overlap in [0, 1)")
        from sahi import AutoDetectionModel

        self.model = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(weights),
                                                        confidence_threshold=confidence, device="cpu", image_size=image_size)
        self.tile_size = tile_size
        self.overlap = overlap

    def detect_raw(self, image):
        from sahi.predict import get_sliced_prediction

        result = get_sliced_prediction(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.model,
                                       slice_height=self.tile_size, slice_width=self.tile_size,
                                       overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
                                       perform_standard_pred=False, postprocess_type="NMS",
                                       postprocess_match_metric="IOU", postprocess_match_threshold=0.5,
                                       postprocess_class_agnostic=False, auto_slice_resolution=False,
                                       verbose=0, progress_bar=False)
        allowed = {"person", "car", "truck", "bus", "motorcycle"}
        return [{"object_type": item.category.name, "track_id": None,
                 "confidence": float(item.score.value), "box": item.bbox.to_xyxy()}
                for item in result.object_prediction_list if item.category.name in allowed]