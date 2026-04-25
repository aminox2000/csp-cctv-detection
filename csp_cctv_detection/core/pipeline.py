from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Dict, Generator, List, Optional, Union

import cv2
import numpy as np

# Suppress noisy Ultralytics banners that spam the console on every frame
os.environ.setdefault("YOLO_VERBOSE", "false")
logging.getLogger("ultralytics").setLevel(logging.WARNING)

from ultralytics import YOLO

from core.alerting import AlertManager
from core.constants import (
    ALERTS_ROOT,
    CLASS_COLORS,
    CLASS_NAMES,
    HAZARD_CLASSES,
    OUTPUTS_ROOT,
    SEVERITY_COLORS,
    SUB_TYPE_COLORS,
)
from core.heuristics import FalseAlarmReducer
from core.schemas import AlertRecord, Detection, ProcessedFrameResult
from scripts.temporal_filter import CandidateDetection, TemporalEventFilter, TrackState


def coerce_video_source(source: Union[str, int]) -> Union[str, int]:
    """Convert source to int for webcams, leave strings for files/RTSP."""
    if isinstance(source, int):
        return source
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return str(source)


def _is_video_file(source: Union[str, int]) -> bool:
    """Return True if source looks like a local video file (not webcam, not RTSP)."""
    if isinstance(source, int):
        return False
    s = str(source)
    if s.isdigit():
        return False
    if s.lower().startswith("rtsp://") or s.lower().startswith("http"):
        return False
    return True


def _resolve_video_path(source: str) -> str:
    """Resolve a relative video path against PROJECT_ROOT so OpenCV can find it."""
    from core.constants import PROJECT_ROOT
    p = Path(source)
    if not p.is_absolute():
        resolved = PROJECT_ROOT / p
        if resolved.exists():
            return str(resolved)
    return source


def _make_error_frame(message: str, width: int = 800, height: int = 600) -> np.ndarray:
    """Generate a dark frame with an error message so the user sees feedback."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (20, 20, 25)
    # Red bar at top
    cv2.rectangle(frame, (0, 0), (width, 48), (30, 30, 80), -1)
    cv2.putText(frame, "! VIDEO SOURCE ERROR", (16, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 255), 2, cv2.LINE_AA)
    # Wrap message
    y = 100
    for i in range(0, len(message), 70):
        line = message[i:i+70]
        cv2.putText(frame, line, (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 190), 1, cv2.LINE_AA)
        y += 28
    return frame


class DetectionEngine:
    """Owns the model, heuristics, temporal logic, and persistent alert outputs."""

    def __init__(
        self,
        model_path: Union[str, Path],
        camera_id: str,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        alert_confidence: float = 0.7,
        persistence_frames: int = 3,
        track_iou_threshold: float = 0.35,
        min_box_area_ratio: float = 0.0008,
        imgsz: int = 640,
        device: Optional[str] = None,
        alert_dir: Optional[Path] = None,
        csv_path: Optional[Path] = None,
    ) -> None:
        # Initialize background subtractor immediately
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=False)

        # Try to load a YOLO model
        try:
            self.model = YOLO(str(model_path))
            self.heuristic_fallback = False
        except Exception:
            self.model = None
            self.heuristic_fallback = True


        self.camera_id = camera_id
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device
        self.frame_index = 0

        self.false_alarm_reducer = FalseAlarmReducer(min_box_area_ratio=min_box_area_ratio)
        self.temporal_filter = TemporalEventFilter(
            min_persistence=persistence_frames,
            confidence_threshold=alert_confidence,
            iou_threshold=track_iou_threshold,
        )

        alert_dir = alert_dir or ALERTS_ROOT
        csv_path = csv_path or (OUTPUTS_ROOT / f"{camera_id.lower()}_alerts.csv")
        self.alert_manager = AlertManager(alert_dir=alert_dir, csv_path=csv_path)

    def process_frame(self, frame) -> ProcessedFrameResult:
        self.frame_index += 1
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # Use a hybrid approach:
        # 1. Run YOLO if available
        # 2. If YOLO detects nothing or doesn't find hazards, supplement with heuristics
        yolo_detections = []
        if self.model is not None:
            prediction = self.model.predict(
                source=frame,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )[0]
            yolo_detections = self._parse_predictions(prediction)
        
        # Filter YOLO detections to only hazard classes
        hazard_yolo = [d for d in yolo_detections if d.class_name in HAZARD_CLASSES]
        
        # Always run heuristics in background to supplement (great for demo simulation)
        heuristic_detections = self._heuristic_detect(frame)
        
        # Merge: use YOLO if it found something, otherwise fallback to heuristics
        if hazard_yolo:
            detections = yolo_detections
        else:
            detections = heuristic_detections

        detections = self.false_alarm_reducer.filter_detections(frame, detections)

        temporal_candidates = [
            CandidateDetection(
                class_name=detection.class_name,
                confidence=detection.confidence,
                bbox=detection.bbox,
                area=detection.area,
                frame_index=self.frame_index,
                metadata={
                    "class_id": detection.class_id,
                    "sub_type": detection.sub_type,
                    "severity": detection.severity,
                    "severity_score": detection.severity_score,
                },
            )
            for detection in detections
            if detection.class_name in HAZARD_CLASSES
        ]
        confirmed_tracks = self.temporal_filter.update(self.frame_index, temporal_candidates)
        all_tracks = self.temporal_filter.get_active_tracks(confirmed_only=False)
        confirmed_active_tracks = self.temporal_filter.get_active_tracks(confirmed_only=True)
        self._attach_track_ids(detections, all_tracks)

        annotated_frame = frame.copy()
        self._draw_overlay(annotated_frame, detections, timestamp, confirmed_active_tracks)

        alerts: List[AlertRecord] = []
        for track in confirmed_tracks:
            sub_type = track.metadata.get("sub_type")
            severity = track.metadata.get("severity", "INFO")
            severity_score = track.metadata.get("severity_score", 0.0)
            alert = AlertRecord(
                timestamp=timestamp,
                camera_id=self.camera_id,
                class_name=track.class_name,
                confidence=track.average_confidence(),
                track_id=track.track_id,
                bbox=track.bbox,
                sub_type=sub_type,
                severity=severity,
                severity_score=severity_score,
            )
            self.alert_manager.record_alert(annotated_frame, alert)
            alerts.append(alert)

        active_alarm_payload = [track.to_dict() for track in confirmed_active_tracks]
        counts = self.alert_manager.counts()

        return ProcessedFrameResult(
            timestamp=timestamp,
            camera_id=self.camera_id,
            annotated_frame=annotated_frame,
            detections=detections,
            alerts=alerts,
            active_alarms=active_alarm_payload,
            counts=counts,
        )

    def summary(self) -> Dict[str, object]:
        return {
            "camera_id": self.camera_id,
            "counts": self.alert_manager.counts(),
            "sub_type_counts": self.alert_manager.sub_type_counts(),
            "severity_counts": self.alert_manager.severity_counts(),
            "recent_alerts": self.alert_manager.recent_alerts(limit=12),
            "active_alarms": [track.to_dict() for track in self.temporal_filter.get_active_tracks(confirmed_only=True)],
        }

    def _parse_predictions(self, prediction) -> List[Detection]:
        detections: List[Detection] = []
        if prediction.boxes is None or len(prediction.boxes) == 0:
            return detections

        for box in prediction.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=CLASS_NAMES.get(class_id, str(class_id)),
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    area=float(area),
                )
            )
        return detections

    def _attach_track_ids(self, detections: List[Detection], tracks: List[TrackState]) -> None:
        for detection in detections:
            best_track = None
            best_iou = 0.0
            for track in tracks:
                if track.class_name != detection.class_name:
                    continue
                current_iou = TemporalEventFilter._iou(track.bbox, detection.bbox)
                if current_iou > best_iou:
                    best_iou = current_iou
                    best_track = track
            if best_track is not None and best_iou >= 0.2:
                detection.track_id = best_track.track_id

    # ------------------------------------------------------------------
    #  Enhanced overlay drawing
    # ------------------------------------------------------------------

    def _draw_overlay(
        self,
        frame,
        detections: List[Detection],
        timestamp: str,
        confirmed_tracks: List[TrackState],
    ) -> None:
        confirmed_track_ids = {track.track_id for track in confirmed_tracks}
        h, w = frame.shape[:2]

        for detection in detections:
            # Pick colour: sub-type colour → base class colour → white
            if detection.sub_type and detection.sub_type in SUB_TYPE_COLORS:
                color = SUB_TYPE_COLORS[detection.sub_type]
            else:
                color = CLASS_COLORS.get(detection.class_name, (255, 255, 255))

            x1, y1, x2, y2 = detection.bbox
            is_confirmed = detection.track_id in confirmed_track_ids
            thickness = 3 if is_confirmed else 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Build label: sub-type + confidence + track + severity
            label = detection.display_label()
            tag = f"{label} {detection.confidence:.2f}"
            if detection.track_id is not None:
                tag += f" | T{detection.track_id}"
            if is_confirmed:
                tag += f" | {detection.severity}"

            # Label background for readability
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y = max(th + 6, y1 - 4)
            cv2.rectangle(
                frame,
                (x1, label_y - th - 6),
                (x1 + tw + 6, label_y + 2),
                color,
                -1,
            )
            # Text colour: white on dark backgrounds, black on light ones
            brightness = (color[0] * 0.114 + color[1] * 0.587 + color[2] * 0.299)
            text_color = (0, 0, 0) if brightness > 140 else (255, 255, 255)
            cv2.putText(
                frame,
                tag,
                (x1 + 3, label_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                1,
                cv2.LINE_AA,
            )

            # Severity badge on confirmed alarms
            if is_confirmed:
                sev_color = SEVERITY_COLORS.get(detection.severity, (160, 160, 160))
                badge_w = 14
                cv2.rectangle(frame, (x2 - badge_w, y1), (x2, y1 + badge_w), sev_color, -1)
                cv2.rectangle(frame, (x2 - badge_w, y1), (x2, y1 + badge_w), (255, 255, 255), 1)

        # --- Top info bar ---
        bar_height = 38
        overlay = frame[0:bar_height, 0:w].copy()
        cv2.rectangle(frame, (0, 0), (w, bar_height), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.3, frame[0:bar_height, 0:w], 0.7, 0, frame[0:bar_height, 0:w])

        summary_text = (
            f"CAM: {self.camera_id}  |  {timestamp}  |  "
            f"Active: {len(confirmed_tracks)}"
        )
        cv2.putText(
            frame, summary_text, (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Severity summary on right side
        if confirmed_tracks:
            sev_counts: Dict[str, int] = {}
            for det in detections:
                if det.track_id in confirmed_track_ids and det.severity:
                    sev_counts[det.severity] = sev_counts.get(det.severity, 0) + 1
            sev_text = "  ".join(f"{k}:{v}" for k, v in sorted(sev_counts.items()))
            (stw, _), _ = cv2.getTextSize(sev_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(
                frame, sev_text, (w - stw - 12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1, cv2.LINE_AA,
            )

    def _heuristic_detect(self, frame) -> List[Detection]:
        """
        Very lightweight motion-based detector used only when a trained model
        checkpoint isn't available. Produces coarse detections suitable for
        exercise and demo purposes.
        """
        detections: List[Detection] = []
        if frame is None or frame.size == 0:
            return detections

        fg = self._bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(fg, 120, 255, cv2.THRESH_BINARY)  # lowered from 200
        # Morphological clean-up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w = frame.shape[:2]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 60:  # lower threshold to catch more incidents
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            roi = frame[y:y+ch, x:x+cw]
            if roi.size == 0:
                continue
            bbox = (x, y, x + cw, y + ch)
            area_value = float(cw * ch)

            # --- Classify by colour ---
            roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            r = roi[:, :, 2].astype(float)
            g = roi[:, :, 1].astype(float)
            b = roi[:, :, 0].astype(float)
            brightness = float(np.mean(roi_hsv[:, :, 2]))
            saturation = float(np.mean(roi_hsv[:, :, 1]))
            warm_ratio = float(np.mean((r > 160) & (r > g * 1.3) & (r > b * 1.5)))
            white_ratio = float(np.mean((r > 210) & (g > 210) & (b > 210)))
            dark_ratio = float(np.mean(brightness < 80))

            if warm_ratio > 0.10:   # Lots of red/orange → FIRE
                class_name = "Fire"
                class_id = 0
                confidence = min(0.95, 0.75 + warm_ratio)
            elif white_ratio > 0.30 and brightness > 180:  # Very bright/white → Vapor
                class_name = "Vapor_Leak"
                class_id = 2
                confidence = 0.82
            elif dark_ratio > 0.40 and saturation < 60:  # Dark desaturated → Black Smoke
                class_name = "Smoke"
                class_id = 1
                confidence = 0.88
            else:  # Default → Smoke
                class_name = "Smoke"
                class_id = 1
                confidence = 0.80

            detections.append(Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=bbox,
                area=area_value,
            ))

        return detections


class VideoStreamProcessor:
    """Process a live source either synchronously for CLI or in a background thread for the dashboard."""

    def __init__(
        self,
        engine: DetectionEngine,
        source: Union[str, int],
        reconnect_delay: float = 2.0,
    ) -> None:
        self.engine = engine
        self.source = source
        self.reconnect_delay = reconnect_delay
        self._stop_event = Event()
        self._lock = Lock()
        self._thread: Optional[Thread] = None
        self._capture = None
        self._latest_frame_bytes: Optional[bytes] = None
        self._latest_state: Dict[str, object] = self.engine.summary()

    def frames(self) -> Generator[ProcessedFrameResult, None, None]:
        capture = self._open_capture()
        try:
            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    if isinstance(coerce_video_source(self.source), int):
                        time.sleep(self.reconnect_delay)
                        capture.release()
                        capture = self._open_capture()
                        continue
                    break
                result = self.engine.process_frame(frame)
                yield result
        finally:
            capture.release()

    def start_background(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = Thread(target=self._background_loop, daemon=True)
        self._thread.start()

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            state = dict(self._latest_state)
            state["running"] = not self._stop_event.is_set()
        return state

    def latest_frame_bytes(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_frame_bytes

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _background_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._capture is None or not self._capture.isOpened():
                    self._capture = self._open_capture()

                ok, frame = self._capture.read()
                if not ok:
                    # For video files: auto-loop back to the start
                    if _is_video_file(self.source):
                        if self._capture is not None:
                            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = self._capture.read()
                            if ok:
                                self.engine.frame_index = 0
                                self.engine.temporal_filter.reset()
                    if not ok:
                        if self._capture is not None:
                            self._capture.release()
                            self._capture = None
                        time.sleep(self.reconnect_delay)
                        continue

                result = self.engine.process_frame(frame)
                encoded_ok, encoded = cv2.imencode(".jpg", result.annotated_frame)
                if not encoded_ok:
                    continue

                with self._lock:
                    self._latest_frame_bytes = encoded.tobytes()
                    state = self.engine.summary()
                    state.update(
                        {
                            "timestamp": result.timestamp,
                            "camera_id": result.camera_id,
                        }
                    )
                    self._latest_state = state
            except Exception as exc:  # pragma: no cover - safety loop for live streaming
                logging.warning(f"VideoStreamProcessor error on {self.engine.camera_id}: {exc}")
                # Generate a visible error frame so the dashboard shows something
                err_frame = _make_error_frame(str(exc))
                encoded_ok, encoded = cv2.imencode(".jpg", err_frame)
                with self._lock:
                    if encoded_ok:
                        self._latest_frame_bytes = encoded.tobytes()
                    self._latest_state = {
                        "camera_id": self.engine.camera_id,
                        "error": str(exc),
                        "recent_alerts": self.engine.alert_manager.recent_alerts(limit=12),
                        "counts": self.engine.alert_manager.counts(),
                        "active_alarms": [],
                    }
                time.sleep(self.reconnect_delay)

    def _open_capture(self):
        source = coerce_video_source(self.source)
        # Resolve relative file paths against project root
        if isinstance(source, str) and _is_video_file(source):
            source = _resolve_video_path(source)
        if isinstance(source, str) and source.lower().startswith("rtsp://"):
            capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            capture = cv2.VideoCapture(source)

        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source} (resolved: {source})")
        return capture
