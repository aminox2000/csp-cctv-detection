"""Temporal video processing and incident aggregation."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import cv2
except ImportError:  # pragma: no cover - runtime dependency
    cv2 = None

from project.config.contracts import IncidentEvent
from project.config.settings import Settings
from project.cv_module.model import BaseDetector

LOGGER = logging.getLogger(__name__)


class VideoPipeline:
    """Video-to-incident pipeline with temporal persistence filtering."""

    def __init__(self, settings: Settings, detector: BaseDetector) -> None:
        self.settings = settings
        self.detector = detector

    def process_video(
        self,
        video_path: Path | str,
        camera_id: str,
        source_name: str | None = None,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        """Analyze a video file or camera stream and emit aggregated incidents."""
        if cv2 is None:
            raise ImportError("opencv-python is required for video processing.")
        source_ref = str(video_path)
        capture = cv2.VideoCapture(source_ref)
        if not capture.isOpened():
            raise FileNotFoundError(f"Unable to open video source: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        source_path = Path(source_ref)
        source_name = source_name or (source_path.name if source_path.name else camera_id)
        limit = max_frames or self.settings.max_frames or total_frames or 0

        annotated_video_path: str | None = None
        writer = None
        if self.settings.save_annotated_video:
            annotated_video_path = str(
                self.settings.report_output_dir / f"{(source_path.stem or camera_id)}_annotated.mp4"
            )
            writer = cv2.VideoWriter(
                annotated_video_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps if fps > 0 else 25.0,
                (width, height),
            )

        counts = defaultdict(int)
        last_detection_by_class = {}
        last_emitted_frame = defaultdict(lambda: -10_000)
        all_detections = []
        incidents = []
        processed_frames = 0
        frame_index = 0

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                if frame_index % self.settings.frame_stride != 0:
                    frame_index += 1
                    continue

                timestamp_seconds = frame_index / max(fps, 1.0)
                detections = self.detector.predict_frame(frame, camera_id, frame_index, timestamp_seconds)
                incident_detections = [detection for detection in detections if detection.is_incident]
                all_detections.extend(detections)

                detected_incident_classes = {detection.class_name for detection in incident_detections}
                for class_name in self.settings.incident_classes:
                    if class_name in detected_incident_classes:
                        counts[class_name] += 1
                    else:
                        counts[class_name] = 0

                for detection in incident_detections:
                    best_detection = last_detection_by_class.get(detection.class_name)
                    if best_detection is None or detection.confidence > best_detection.confidence:
                        last_detection_by_class[detection.class_name] = detection

                for class_name, count in counts.items():
                    if count < self.settings.persistence_frames:
                        continue
                    if frame_index - last_emitted_frame[class_name] < self.settings.persistence_frames * 6:
                        continue
                    detection = last_detection_by_class.get(class_name)
                    if detection is None:
                        continue
                    incidents.append(
                        self._build_incident(
                            detection=detection,
                            source_name=source_name,
                        )
                    )
                    last_emitted_frame[class_name] = frame_index

                if writer is not None:
                    annotated = self.detector.annotate_frame(frame, detections)
                    writer.write(annotated)

                processed_frames += 1
                frame_index += 1
                if limit and processed_frames >= limit:
                    break
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        LOGGER.info("Processed %s sampled frames from %s", processed_frames, source_name)
        return {
            "video_source": source_ref,
            "camera_id": camera_id,
            "fps": fps,
            "processed_frames": processed_frames,
            "detections": [detection.to_dict() for detection in all_detections],
            "incidents": incidents,
            "annotated_video_path": annotated_video_path,
        }

    def _build_incident(self, detection, source_name: str) -> IncidentEvent:
        """Create a persistent incident object from the best temporal evidence."""
        event_id = f"INC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid4().hex[:6].upper()}"
        location = self.settings.camera_location(detection.camera_id)
        plant_profile = self.settings.load_plant_profile()
        severity_mapping = plant_profile.get("severity_mapping", {})
        return IncidentEvent(
            event_id=event_id,
            detected_class=detection.class_name,
            confidence=detection.confidence,
            timestamp_iso=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            camera_id=detection.camera_id,
            location=location,
            frame_index=detection.frame_index,
            timestamp_seconds=detection.timestamp_seconds,
            bbox=detection.bbox,
            video_source=source_name,
            severity_hint=severity_mapping.get(detection.class_name),
            evidence=[detection],
        )
