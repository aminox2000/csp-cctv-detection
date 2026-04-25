from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.constants import (
    BASE_CLASS_SEVERITY,
    CLASS_NAME_TO_ID,
    SEVERITY_LEVELS,
    SUB_TYPE_SEVERITY,
)
from core.schemas import Detection
from core.classifier import HybridSecondaryClassifier


# ═══════════════════════════════════════════════════════════════════════════
#  Feature extraction helpers
# ═══════════════════════════════════════════════════════════════════════════

def _clamp_bbox(
    bbox: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(frame_width - 1, x1))
    y1 = max(0, min(frame_height - 1, y1))
    x2 = max(x1 + 1, min(frame_width, x2))
    y2 = max(y1 + 1, min(frame_height, y2))
    return x1, y1, x2, y2


def _extract_roi_features(
    frame_shape: Tuple[int, int],
    hsv_frame: np.ndarray,
    gray_frame: np.ndarray,
    flow: Optional[np.ndarray],
    bbox: Tuple[int, int, int, int],
    bgr_frame: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute an extended set of ROI features for classification."""
    frame_height, frame_width = frame_shape
    x1, y1, x2, y2 = _clamp_bbox(bbox, frame_width, frame_height)
    roi_hsv = hsv_frame[y1:y2, x1:x2]
    roi_gray = gray_frame[y1:y2, x1:x2]

    if roi_hsv.size == 0 or roi_gray.size == 0:
        return _empty_features()

    # --- Basic colour statistics ---
    area_ratio = ((x2 - x1) * (y2 - y1)) / float(frame_width * frame_height)
    h_channel = roi_hsv[:, :, 0].astype(np.float32)
    s_channel = roi_hsv[:, :, 1].astype(np.float32)
    v_channel = roi_hsv[:, :, 2].astype(np.float32)

    mean_hue = float(np.mean(h_channel))
    std_hue = float(np.std(h_channel))
    mean_saturation = float(np.mean(s_channel))
    std_saturation = float(np.std(s_channel))
    mean_value = float(np.mean(v_channel))
    std_value = float(np.std(v_channel))
    mean_gray = float(np.mean(roi_gray))

    whiteness = ((255.0 - mean_saturation) / 255.0) * (mean_value / 255.0)
    darkness = max(0.0, 1.0 - (mean_gray / 255.0))

    # --- Edge / texture ---
    edges = cv2.Canny(roi_gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    # Simple texture roughness via Laplacian variance
    laplacian = cv2.Laplacian(roi_gray, cv2.CV_64F)
    texture_variance = float(np.var(laplacian))

    # --- Colour-ratio features (fire-specific) ---
    red_ratio = 0.0
    orange_ratio = 0.0
    warm_pixel_ratio = 0.0
    if bgr_frame is not None:
        roi_bgr = bgr_frame[y1:y2, x1:x2].astype(np.float32)
        if roi_bgr.size > 0:
            b_ch, g_ch, r_ch = roi_bgr[:, :, 0], roi_bgr[:, :, 1], roi_bgr[:, :, 2]
            total_px = float(roi_bgr.shape[0] * roi_bgr.shape[1])
            # Red-dominant pixels
            red_mask = (r_ch > 150) & (r_ch > g_ch * 1.4) & (r_ch > b_ch * 1.8)
            red_ratio = float(np.sum(red_mask)) / max(total_px, 1.0)
            # Orange-dominant pixels (fire/ember)
            orange_mask = (r_ch > 160) & (g_ch > 80) & (g_ch < 180) & (b_ch < 100)
            orange_ratio = float(np.sum(orange_mask)) / max(total_px, 1.0)
            # General warm pixels
            warm_mask = (r_ch > g_ch) & (g_ch > b_ch) & (r_ch > 120)
            warm_pixel_ratio = float(np.sum(warm_mask)) / max(total_px, 1.0)

    # --- Smoke colour distribution ---
    # Fraction of low-saturation pixels (smoke-like)
    low_sat_mask = s_channel < 50
    low_sat_ratio = float(np.sum(low_sat_mask)) / max(float(s_channel.size), 1.0)

    # Brightness buckets for smoke classification
    dark_pixel_ratio = float(np.sum(v_channel < 80)) / max(float(v_channel.size), 1.0)
    mid_pixel_ratio = float(np.sum((v_channel >= 80) & (v_channel < 180))) / max(float(v_channel.size), 1.0)
    bright_pixel_ratio = float(np.sum(v_channel >= 180)) / max(float(v_channel.size), 1.0)

    # --- Motion features ---
    motion = 0.0
    vertical_motion = 0.0
    horizontal_motion = 0.0
    motion_variance = 0.0
    upward_motion_ratio = 0.0
    if flow is not None:
        roi_flow = flow[y1:y2, x1:x2]
        if roi_flow.size > 0:
            magnitude, _ = cv2.cartToPolar(roi_flow[..., 0], roi_flow[..., 1])
            motion = float(np.mean(magnitude))
            motion_variance = float(np.var(magnitude))
            vertical_motion = float(np.mean(roi_flow[..., 1]))
            horizontal_motion = float(np.mean(np.abs(roi_flow[..., 0])))
            # Fraction of pixels with upward motion (negative y in image coords)
            upward_pixels = roi_flow[..., 1] < -0.3
            upward_motion_ratio = float(np.sum(upward_pixels)) / max(float(upward_pixels.size), 1.0)

    # --- Spatial spread (dispersion) ---
    aspect_ratio = float(x2 - x1) / max(float(y2 - y1), 1.0)

    return {
        "area_ratio": round(area_ratio, 6),
        "mean_hue": round(mean_hue, 3),
        "std_hue": round(std_hue, 3),
        "mean_saturation": round(mean_saturation, 3),
        "std_saturation": round(std_saturation, 3),
        "mean_value": round(mean_value, 3),
        "std_value": round(std_value, 3),
        "whiteness": round(whiteness, 4),
        "darkness": round(darkness, 4),
        "edge_density": round(edge_density, 4),
        "texture_variance": round(texture_variance, 2),
        "red_ratio": round(red_ratio, 4),
        "orange_ratio": round(orange_ratio, 4),
        "warm_pixel_ratio": round(warm_pixel_ratio, 4),
        "low_sat_ratio": round(low_sat_ratio, 4),
        "dark_pixel_ratio": round(dark_pixel_ratio, 4),
        "mid_pixel_ratio": round(mid_pixel_ratio, 4),
        "bright_pixel_ratio": round(bright_pixel_ratio, 4),
        "motion": round(motion, 4),
        "motion_variance": round(motion_variance, 4),
        "vertical_motion": round(vertical_motion, 4),
        "horizontal_motion": round(horizontal_motion, 4),
        "upward_motion_ratio": round(upward_motion_ratio, 4),
        "aspect_ratio": round(aspect_ratio, 3),
    }


def _empty_features() -> Dict[str, float]:
    keys = [
        "area_ratio", "mean_hue", "std_hue", "mean_saturation", "std_saturation",
        "mean_value", "std_value", "whiteness", "darkness", "edge_density",
        "texture_variance", "red_ratio", "orange_ratio", "warm_pixel_ratio",
        "low_sat_ratio", "dark_pixel_ratio", "mid_pixel_ratio", "bright_pixel_ratio",
        "motion", "motion_variance", "vertical_motion", "horizontal_motion",
        "upward_motion_ratio", "aspect_ratio",
    ]
    return {k: 0.0 for k in keys}


# ═══════════════════════════════════════════════════════════════════════════
#  Smoke sub-type classifier
# ═══════════════════════════════════════════════════════════════════════════

class SmokeClassifier:
    """Classify a Smoke detection into Black / Gray / White / Thin_Haze."""

    @staticmethod
    def classify(features: Dict[str, float]) -> str:
        darkness = features["darkness"]
        mean_value = features["mean_value"]
        mean_saturation = features["mean_saturation"]
        low_sat_ratio = features["low_sat_ratio"]
        dark_pixel_ratio = features["dark_pixel_ratio"]
        bright_pixel_ratio = features["bright_pixel_ratio"]
        edge_density = features["edge_density"]
        area_ratio = features["area_ratio"]

        # Black smoke: very dark, dense, low brightness
        if darkness > 0.55 and dark_pixel_ratio > 0.45 and mean_value < 100:
            return "Black_Smoke"

        # White smoke: bright, low saturation, high whiteness
        if (
            mean_value > 170
            and mean_saturation < 55
            and low_sat_ratio > 0.6
            and bright_pixel_ratio > 0.35
        ):
            return "White_Smoke"

        # Thin haze: very translucent, small edge density, often large area
        if (
            edge_density < 0.06
            and low_sat_ratio > 0.5
            and mean_value > 140
            and area_ratio > 0.08
        ):
            return "Thin_Haze"

        # Default: gray smoke
        return "Gray_Smoke"


# ═══════════════════════════════════════════════════════════════════════════
#  Fire sub-type classifier
# ═══════════════════════════════════════════════════════════════════════════

class FireClassifier:
    """Classify a Fire detection into Active_Blaze / Small_Flame / Ember_Glow."""

    @staticmethod
    def classify(features: Dict[str, float]) -> str:
        red_ratio = features["red_ratio"]
        orange_ratio = features["orange_ratio"]
        warm_pixel_ratio = features["warm_pixel_ratio"]
        mean_value = features["mean_value"]
        area_ratio = features["area_ratio"]
        edge_density = features["edge_density"]
        motion = features["motion"]

        # Active blaze: large, bright, lots of warm/red pixels, strong motion
        if (
            area_ratio > 0.02
            and (red_ratio > 0.15 or orange_ratio > 0.2)
            and mean_value > 160
            and motion > 0.8
        ):
            return "Active_Blaze"

        # Ember / glow: low brightness warm pixels, little motion
        if (
            warm_pixel_ratio > 0.2
            and mean_value < 140
            and motion < 0.6
            and edge_density < 0.12
        ):
            return "Ember_Glow"

        # Default: small flame
        return "Small_Flame"


# ═══════════════════════════════════════════════════════════════════════════
#  Vapor sub-type classifier
# ═══════════════════════════════════════════════════════════════════════════

class VaporClassifier:
    """Classify a Vapor_Leak into HTF_Leak / Steam_Vent / Condensation."""

    @staticmethod
    def classify(features: Dict[str, float]) -> str:
        whiteness = features["whiteness"]
        mean_value = features["mean_value"]
        mean_saturation = features["mean_saturation"]
        motion = features["motion"]
        horizontal_motion = features["horizontal_motion"]
        vertical_motion = features["vertical_motion"]
        area_ratio = features["area_ratio"]
        warm_pixel_ratio = features["warm_pixel_ratio"]

        # HTF leak: warm-tinted vapor with horizontal dispersion, moderate motion
        if (
            warm_pixel_ratio > 0.08
            and horizontal_motion > abs(vertical_motion) * 0.8
            and motion > 0.5
            and mean_value > 130
        ):
            return "HTF_Leak"

        # Condensation: very white, low motion, often small and static
        if (
            whiteness > 0.75
            and motion < 0.4
            and mean_saturation < 40
            and area_ratio < 0.05
        ):
            return "Condensation"

        # Default: steam vent
        return "Steam_Vent"


# ═══════════════════════════════════════════════════════════════════════════
#  Severity scoring
# ═══════════════════════════════════════════════════════════════════════════

def compute_severity(
    detection: Detection,
    features: Dict[str, float],
) -> Tuple[str, float]:
    """
    Return (severity_label, severity_score) for a detection.

    The score is a continuous value in [0, 1] combining:
      - base severity from sub-type mapping
      - confidence boost
      - area/motion modifiers
    """
    sub = detection.sub_type
    if sub and sub in SUB_TYPE_SEVERITY:
        base_label = SUB_TYPE_SEVERITY[sub]
    else:
        base_label = BASE_CLASS_SEVERITY.get(detection.class_name, "INFO")

    base_value = SEVERITY_LEVELS[base_label] / 4.0  # normalise to [0, 1]

    # Continuous modifiers
    conf_boost = detection.confidence * 0.15
    area_boost = min(features.get("area_ratio", 0.0) * 3.0, 0.15)
    motion_boost = min(features.get("motion", 0.0) * 0.05, 0.10)

    score = min(1.0, base_value + conf_boost + area_boost + motion_boost)

    # Map back to discrete label based on score thresholds
    if score >= 0.85:
        label = "CRITICAL"
    elif score >= 0.65:
        label = "HIGH"
    elif score >= 0.40:
        label = "MODERATE"
    elif score >= 0.20:
        label = "LOW"
    else:
        label = "INFO"

    return label, round(score, 3)


# ═══════════════════════════════════════════════════════════════════════════
#  Main false-alarm reducer (upgraded)
# ═══════════════════════════════════════════════════════════════════════════

class FalseAlarmReducer:
    """
    Lightweight heuristic layer that:
      1. Suppresses the most common false alarms in outdoor industrial CCTV feeds.
      2. Refines Smoke/Fire/Vapor into granular sub-types via Hybrid CNN.
      3. Computes a severity score for every accepted detection.
    """

    def __init__(self, min_box_area_ratio: float = 0.0008) -> None:
        self.min_box_area_ratio = min_box_area_ratio
        self.previous_gray: Optional[np.ndarray] = None
        self._hybrid_clf = HybridSecondaryClassifier()

    def filter_detections(
        self, frame: np.ndarray, detections: List[Detection]
    ) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []

        frame_height, frame_width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        flow = None
        if self.previous_gray is not None and self.previous_gray.shape == gray.shape:
            flow = cv2.calcOpticalFlowFarneback(
                self.previous_gray, gray, None,
                0.5, 3, 15, 3, 5, 1.2, 0,
            )

        accepted: List[Detection] = []
        for detection in detections:
            roi_features = _extract_roi_features(
                frame_shape=(frame_height, frame_width),
                hsv_frame=hsv,
                gray_frame=gray,
                flow=flow,
                bbox=detection.bbox,
                bgr_frame=frame,
            )
            detection.roi_stats = roi_features

            rejection_reason = self._reject_reason(detection.class_name, roi_features)
            if rejection_reason:
                detection.rejected_reason = rejection_reason
                continue

            # Refine smoke ↔ vapor before sub-typing
            self._refine_smoke_vs_vapor(detection, roi_features)

            # Sub-type classification via Hybrid Deep Learning Classifier
            self._classify_sub_type(detection, frame, roi_features)

            # Severity scoring
            severity_label, severity_score = compute_severity(detection, roi_features)
            detection.severity = severity_label
            detection.severity_score = severity_score

            accepted.append(detection)

        self.previous_gray = gray
        return accepted

    # ------------------------------------------------------------------
    #  False-alarm rejection rules
    # ------------------------------------------------------------------

    def _reject_reason(
        self, class_name: str, features: Dict[str, float]
    ) -> Optional[str]:
        area_ratio = features["area_ratio"]
        mean_value = features["mean_value"]
        mean_saturation = features["mean_saturation"]
        motion = features["motion"]
        edge_density = features["edge_density"]
        whiteness = features["whiteness"]
        horizontal_motion = features["horizontal_motion"]
        vertical_motion = features["vertical_motion"]
        std_saturation = features["std_saturation"]
        texture_variance = features["texture_variance"]

        # Tiny bright spots (lens flare, reflections)
        if area_ratio < self.min_box_area_ratio and mean_value > 210:
            return "tiny_bright_region"

        # Sunlight reflections mis-classified as fire
        if (
            class_name == "Fire"
            and area_ratio < 0.005
            and mean_value > 235
            and mean_saturation < 45
            and motion < 0.5
        ):
            return "sunlight_reflection"

        # Fire with no warm colour content — likely a false alarm
        if (
            class_name == "Fire"
            and features["red_ratio"] < 0.02
            and features["orange_ratio"] < 0.02
            and features["warm_pixel_ratio"] < 0.05
            and mean_value > 180
        ):
            return "no_fire_colour_signature"

        # Clouds or uniform sky mis-detected as smoke
        if (
            class_name in {"Smoke", "Vapor_Leak"}
            and area_ratio > 0.45
            and whiteness > 0.7
            and motion < 0.35
        ):
            return "cloud_or_shadow"

        # Dust (high saturation, strong horizontal motion, sharp edges)
        if (
            class_name == "Smoke"
            and mean_saturation > 95
            and edge_density > 0.18
            and horizontal_motion > abs(vertical_motion) * 1.2
        ):
            return "dust_like_motion"

        # Very dark region claimed as vapor
        if (
            class_name == "Vapor_Leak"
            and mean_value < 105
            and features["darkness"] > 0.55
        ):
            return "too_dark_for_vapor"

        # Static textured surfaces (pipes, structures) — high texture, no motion
        if (
            class_name in {"Smoke", "Vapor_Leak"}
            and texture_variance > 2500
            and motion < 0.25
            and edge_density > 0.22
        ):
            return "static_textured_surface"

        return None

    # ------------------------------------------------------------------
    #  Smoke ↔ Vapor refinement
    # ------------------------------------------------------------------

    def _refine_smoke_vs_vapor(
        self, detection: Detection, features: Dict[str, float]
    ) -> None:
        if detection.class_name not in {"Smoke", "Vapor_Leak"}:
            return

        whiteness = features["whiteness"]
        mean_value = features["mean_value"]
        darkness = features["darkness"]
        motion = features["motion"]
        horizontal_motion = features["horizontal_motion"]
        vertical_motion = features["vertical_motion"]
        low_sat_ratio = features["low_sat_ratio"]
        warm_pixel_ratio = features["warm_pixel_ratio"]

        # White, bright, horizontally dispersing → vapor
        if (
            whiteness > 0.72
            and mean_value > 165
            and motion > 0.6
            and horizontal_motion >= abs(vertical_motion)
            and low_sat_ratio > 0.5
        ):
            detection.class_name = "Vapor_Leak"
            detection.class_id = CLASS_NAME_TO_ID["Vapor_Leak"]
            return

        # Dark, rising plume → smoke
        if darkness > 0.28 and vertical_motion < -0.05:
            detection.class_name = "Smoke"
            detection.class_id = CLASS_NAME_TO_ID["Smoke"]
            return

        # Warm-tinted vapor (HTF specific)
        if (
            detection.class_name == "Smoke"
            and warm_pixel_ratio > 0.06
            and whiteness > 0.55
            and mean_value > 150
            and horizontal_motion > 0.3
        ):
            detection.class_name = "Vapor_Leak"
            detection.class_id = CLASS_NAME_TO_ID["Vapor_Leak"]

    # ------------------------------------------------------------------
    #  Sub-type classification
    # ------------------------------------------------------------------

    def _classify_sub_type(
        self, detection: Detection, frame: np.ndarray, features: Dict[str, float]
    ) -> None:
        if detection.class_name in {"Smoke", "Fire", "Vapor_Leak"}:
            x1, y1, x2, y2 = detection.bbox
            roi_bgr = frame[y1:y2, x1:x2]
            detection.sub_type = self._hybrid_clf.predict(roi_bgr, detection.class_name, features)
        # Normal → no sub-type
