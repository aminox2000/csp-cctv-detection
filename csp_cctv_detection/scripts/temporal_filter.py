from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class CandidateDetection:
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    area: float
    frame_index: int
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class TrackState:
    track_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    first_seen_frame: int
    last_seen_frame: int
    last_confidence: float
    consecutive_frames: int = 1
    age: int = 1
    missed_frames: int = 0
    confirmed: bool = False
    peak_confidence: float = 0.0
    area_history: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    confidence_history: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    metadata: Dict[str, object] = field(default_factory=dict)

    def update(self, detection: CandidateDetection) -> None:
        if detection.frame_index == self.last_seen_frame + 1:
            self.consecutive_frames += 1
        else:
            self.consecutive_frames = 1

        self.age += 1
        self.missed_frames = 0
        self.bbox = detection.bbox
        self.last_seen_frame = detection.frame_index
        self.last_confidence = detection.confidence
        self.peak_confidence = max(self.peak_confidence, detection.confidence)
        self.area_history.append(detection.area)
        self.confidence_history.append(detection.confidence)
        self.metadata = dict(detection.metadata)

    def mark_missed(self) -> None:
        self.missed_frames += 1

    def average_confidence(self) -> float:
        if not self.confidence_history:
            return self.last_confidence
        return sum(self.confidence_history) / len(self.confidence_history)

    def to_dict(self) -> Dict[str, object]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "bbox": list(self.bbox),
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "last_confidence": round(self.last_confidence, 4),
            "average_confidence": round(self.average_confidence(), 4),
            "consecutive_frames": self.consecutive_frames,
            "confirmed": self.confirmed,
            "missed_frames": self.missed_frames,
            "sub_type": self.metadata.get("sub_type"),
            "severity": self.metadata.get("severity", "INFO"),
            "severity_score": self.metadata.get("severity_score", 0.0),
        }


class TemporalEventFilter:
    """
    Track detections over consecutive frames and confirm alarms only when
    detections persist naturally in time.
    """

    def __init__(
        self,
        min_persistence: int = 3,
        confidence_threshold: float = 0.7,
        iou_threshold: float = 0.35,
        max_missing_frames: int = 1,
        min_area_stability: float = 0.55,
        min_growth_ratio: float = 0.9,
    ) -> None:
        self.min_persistence = min_persistence
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.min_area_stability = min_area_stability
        self.min_growth_ratio = min_growth_ratio
        self._next_track_id = 1
        self._tracks: Dict[int, TrackState] = {}

    def update(self, frame_index: int, detections: List[CandidateDetection]) -> List[TrackState]:
        matched_track_ids = set()
        newly_confirmed: List[TrackState] = []

        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            matched_track = self._find_best_track(detection, matched_track_ids)
            if matched_track is None:
                matched_track = self._create_track(detection)
            else:
                matched_track.update(detection)
            matched_track_ids.add(matched_track.track_id)

        stale_track_ids: List[int] = []
        for track_id, track in self._tracks.items():
            if track_id not in matched_track_ids:
                track.mark_missed()
                if track.missed_frames > self.max_missing_frames:
                    stale_track_ids.append(track_id)
                    continue

            if not track.confirmed and self._should_confirm(track):
                track.confirmed = True
                newly_confirmed.append(track)

        for track_id in stale_track_ids:
            self._tracks.pop(track_id, None)

        return newly_confirmed

    def get_active_tracks(self, confirmed_only: bool = False) -> List[TrackState]:
        active_tracks = []
        for track in self._tracks.values():
            if track.missed_frames > self.max_missing_frames:
                continue
            if confirmed_only and not track.confirmed:
                continue
            active_tracks.append(track)
        return sorted(active_tracks, key=lambda item: item.last_seen_frame, reverse=True)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def _find_best_track(
        self,
        detection: CandidateDetection,
        matched_track_ids: set,
    ) -> Optional[TrackState]:
        best_track: Optional[TrackState] = None
        best_iou = 0.0

        for track in self._tracks.values():
            if track.track_id in matched_track_ids:
                continue
            if track.class_name != detection.class_name:
                continue
            if detection.frame_index - track.last_seen_frame > self.max_missing_frames + 1:
                continue

            current_iou = self._iou(track.bbox, detection.bbox)
            if current_iou >= self.iou_threshold and current_iou > best_iou:
                best_iou = current_iou
                best_track = track

        return best_track

    def _create_track(self, detection: CandidateDetection) -> TrackState:
        track = TrackState(
            track_id=self._next_track_id,
            class_name=detection.class_name,
            bbox=detection.bbox,
            first_seen_frame=detection.frame_index,
            last_seen_frame=detection.frame_index,
            last_confidence=detection.confidence,
            peak_confidence=detection.confidence,
            metadata=dict(detection.metadata),
        )
        track.area_history.append(detection.area)
        track.confidence_history.append(detection.confidence)
        self._tracks[self._next_track_id] = track
        self._next_track_id += 1
        return track

    def _should_confirm(self, track: TrackState) -> bool:
        if track.consecutive_frames < self.min_persistence:
            return False
        if track.average_confidence() < self.confidence_threshold:
            return False
        if len(track.area_history) < 2:
            return False

        areas = list(track.area_history)
        min_area = min(areas)
        max_area = max(areas)
        if max_area == 0:
            return False

        stability_ratio = min_area / max_area
        growth_ratio = areas[-1] / max(areas[0], 1e-6)
        return stability_ratio >= self.min_area_stability or growth_ratio >= self.min_growth_ratio

    @staticmethod
    def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

