"""YOLOv8 detector wrapper and demo fallback for CSP incident detection."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from project.config.contracts import BoundingBox, DetectionResult
from project.config.settings import Settings

LOGGER = logging.getLogger(__name__)

try:
    import cv2
except ImportError:  # pragma: no cover - runtime dependency
    cv2 = None

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional dependency at runtime
    YOLO = None


class BaseDetector(ABC):
    """Common detector interface used by the video pipeline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def predict_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[DetectionResult]:
        """Run inference on one frame."""

    def annotate_frame(self, frame: np.ndarray, detections: list[DetectionResult]) -> np.ndarray:
        """Draw detections on a copy of the frame for demos and exports."""
        if cv2 is None:
            return frame
        annotated = frame.copy()
        for detection in detections:
            color = (0, 0, 255) if detection.class_name == "fire" else (0, 165, 255)
            if detection.class_name == "vapor_leak":
                color = (255, 255, 0)
            if not detection.is_incident:
                color = (120, 120, 120)

            x1 = int(detection.bbox.x1)
            y1 = int(detection.bbox.y1)
            x2 = int(detection.bbox.x2)
            y2 = int(detection.bbox.y2)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated


class YOLOIncidentDetector(BaseDetector):
    """Ultralytics YOLOv8 wrapper for production training and inference."""

    def __init__(self, settings: Settings, weights: str | Path) -> None:
        if YOLO is None:
            raise ImportError("ultralytics is required for YOLO inference.")
        super().__init__(settings)
        self.weights = str(weights)
        self.model = YOLO(self.weights)

    def predict_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[DetectionResult]:
        results = self.model.predict(
            source=frame,
            conf=self.settings.detector_confidence_threshold,
            iou=self.settings.detector_iou_threshold,
            verbose=False,
        )[0]
        names = results.names
        detections: list[DetectionResult] = []

        if results.boxes is None:
            return detections

        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        labels = results.boxes.cls.cpu().numpy().astype(int)

        for bbox_xyxy, score, label_idx in zip(boxes_xyxy, scores, labels, strict=False):
            class_name = names[label_idx]
            detection = DetectionResult(
                class_name=class_name,
                confidence=float(score),
                bbox=BoundingBox(*[float(value) for value in bbox_xyxy.tolist()]),
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                camera_id=camera_id,
                is_incident=class_name in self.settings.incident_classes,
            )
            detections.append(detection)
        return detections


class HeuristicFallbackDetector(BaseDetector):
    """Very small heuristic detector for demos before custom weights are available."""

    def predict_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[DetectionResult]:
        if cv2 is None:
            raise ImportError("opencv-python is required for heuristic frame analysis.")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detections: list[DetectionResult] = []
        detections.extend(self._detect_fire(frame, hsv, camera_id, frame_index, timestamp_seconds))
        detections.extend(self._detect_smoke(frame, hsv, camera_id, frame_index, timestamp_seconds))
        detections.extend(self._detect_vapor(frame, hsv, camera_id, frame_index, timestamp_seconds))
        return detections

    def _mask_to_detections(
        self,
        mask: np.ndarray,
        class_name: str,
        confidence: float,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
        min_area: int,
    ) -> list[DetectionResult]:
        detections: list[DetectionResult] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            detections.append(
                DetectionResult(
                    class_name=class_name,
                    confidence=confidence,
                    bbox=BoundingBox(float(x), float(y), float(x + width), float(y + height)),
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    camera_id=camera_id,
                    is_incident=class_name in self.settings.incident_classes,
                )
            )
        return detections

    def _detect_fire(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[DetectionResult]:
        lower_orange = np.array([0, 120, 140], dtype=np.uint8)
        upper_orange = np.array([35, 255, 255], dtype=np.uint8)
        fire_mask = cv2.inRange(hsv, lower_orange, upper_orange)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        return self._mask_to_detections(
            fire_mask,
            "fire",
            0.55,
            camera_id,
            frame_index,
            timestamp_seconds,
            min_area=max(300, frame.shape[0] * frame.shape[1] // 700),
        )

    def _detect_smoke(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[DetectionResult]:
        lower_gray = np.array([0, 0, 50], dtype=np.uint8)
        upper_gray = np.array([180, 70, 210], dtype=np.uint8)
        smoke_mask = cv2.inRange(hsv, lower_gray, upper_gray)
        smoke_mask = cv2.GaussianBlur(smoke_mask, (9, 9), 0)
        _, smoke_mask = cv2.threshold(smoke_mask, 90, 255, cv2.THRESH_BINARY)
        return self._mask_to_detections(
            smoke_mask,
            "smoke",
            0.45,
            camera_id,
            frame_index,
            timestamp_seconds,
            min_area=max(900, frame.shape[0] * frame.shape[1] // 250),
        )

    def _detect_vapor(
        self,
        frame: np.ndarray,
        hsv: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[DetectionResult]:
        lower_vapor = np.array([80, 0, 150], dtype=np.uint8)
        upper_vapor = np.array([140, 60, 255], dtype=np.uint8)
        vapor_mask = cv2.inRange(hsv, lower_vapor, upper_vapor)
        vapor_mask = cv2.morphologyEx(vapor_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return self._mask_to_detections(
            vapor_mask,
            "vapor_leak",
            0.40,
            camera_id,
            frame_index,
            timestamp_seconds,
            min_area=max(850, frame.shape[0] * frame.shape[1] // 220),
        )


def load_detector(settings: Settings) -> BaseDetector:
    """Select the best detector available in the current environment."""
    if settings.detector_weights and settings.detector_weights.exists():
        LOGGER.info("Loading custom YOLO weights from %s", settings.detector_weights)
        return YOLOIncidentDetector(settings, settings.detector_weights)

    if not settings.allow_heuristic_detector:
        LOGGER.info("Falling back to base YOLO model %s", settings.yolo_model_name)
        return YOLOIncidentDetector(settings, settings.yolo_model_name)

    LOGGER.warning(
        "Custom detector weights were not found. Using the heuristic fallback detector for demo purposes."
    )
    return HeuristicFallbackDetector(settings)
