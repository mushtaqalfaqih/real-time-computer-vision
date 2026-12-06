from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

BoundingBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    bbox: BoundingBox


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: object) -> List[Detection]:
        """Run object detection on a single frame or frame metadata object."""


class StaticDetectionsDetector(BaseDetector):
    """Deterministic detector for unit tests, benchmarks, and lightweight pipelines."""

    def __init__(self, scripted_frames: List[List[Detection]]) -> None:
        self._scripted_frames = scripted_frames
        self._cursor = 0

    def detect(self, frame: object = None) -> List[Detection]:
        if not self._scripted_frames:
            return []
        idx = min(self._cursor, len(self._scripted_frames) - 1)
        self._cursor += 1
        return list(self._scripted_frames[idx])


class YoloDetectorAdapter(BaseDetector):
    """Optional adapter for Ultralytics YOLO when installed in the runtime environment."""

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is None:
            from ultralytics import YOLO  # type: ignore[import-not-found]

            self._model = YOLO(self.model_path)

    def detect(self, frame: object) -> List[Detection]:
        self._ensure_model()
        results = self._model.predict(source=frame, conf=self.conf_threshold, verbose=False)
        detections: List[Detection] = []
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                class_name = str(names.get(cls_id, cls_id))
                detections.append(
                    Detection(
                        class_name=class_name,
                        confidence=round(conf, 4),
                        bbox=(x1, y1, x2, y2),
                    )
                )
        return detections
