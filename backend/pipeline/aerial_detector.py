from backend.evaluate import sha256_file


EXPECTED_SHA256 = "e5f2685462a10a24e05bd6e5db33e11eb46e0113c96b3440db61483d70831a60"
EXPECTED_NAMES = {0: "pedestrian", 1: "people", 2: "bicycle", 3: "car", 4: "van", 5: "truck",
                  6: "tricycle", 7: "awning-tricycle", 8: "bus", 9: "motor"}
CLASS_MAP = {"pedestrian": "person", "people": "person", "car": "car", "truck": "truck",
             "bus": "bus", "motor": "motorcycle"}


def canonical_detections(result, keep_van=False):
    detections = []
    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        if name in CLASS_MAP or (keep_van and name == "van"):
            detections.append({"object_type": CLASS_MAP.get(name, name), "track_id": None,
                               "confidence": float(box.conf.item()), "box": box.xyxy[0].tolist()})
    return detections


class VisDroneDetector:
    def __init__(self, weights, confidence=0.25, image_size=1280):
        if image_size <= 0 or image_size % 32:
            raise ValueError("Inference image size must be a positive multiple of 32")
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be greater than zero and at most one")
        if sha256_file(weights) != EXPECTED_SHA256:
            raise ValueError("Aerial checkpoint hash does not match the pinned model")
        import torch
        from ultralytics import YOLO
        from ultralytics.nn import modules
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import IterableSimpleNamespace

        known = {"ultralytics.nn.tasks.DetectionModel": DetectionModel,
                 "ultralytics.yolo.utils.IterableSimpleNamespace": IterableSimpleNamespace}
        for name in ("Bottleneck", "Detect", "DFL", "C2f", "SPPF", "Conv", "Concat"):
            known["ultralytics.nn.modules." + name] = getattr(modules, name)
        for name in ("SiLU", "Upsample", "Conv2d", "BatchNorm2d", "ModuleList", "MaxPool2d", "Sequential"):
            value = getattr(torch.nn, name)
            known[value.__module__ + "." + value.__name__] = value
        required = set(torch.serialization.get_unsafe_globals_in_checkpoint(str(weights)))
        if required - known.keys():
            raise ValueError("Aerial checkpoint contains unapproved serialized globals")
        with torch.serialization.safe_globals([(known[name], name) for name in sorted(required)]):
            checkpoint = torch.load(str(weights), map_location="cpu", weights_only=True)
        model = checkpoint.get("ema") or checkpoint.get("model")
        if not isinstance(model, DetectionModel) or model.names != EXPECTED_NAMES:
            raise ValueError("Aerial checkpoint model or class names do not match the expected schema")
        self.model = YOLO("yolov8n.yaml")
        self.model.model = model.float().eval()
        self.confidence = confidence
        self.image_size = image_size

    def detect_raw(self, image, keep_van=False):
        result = self.model.predict(image, conf=self.confidence, imgsz=self.image_size,
                                    classes=[0, 1, 3, 4, 5, 8, 9] if keep_van else [0, 1, 3, 5, 8, 9], verbose=False)[0]
        return canonical_detections(result, keep_van)