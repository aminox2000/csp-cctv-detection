from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "dataset"
CONFIGS_ROOT = PROJECT_ROOT / "configs"
MODELS_ROOT = PROJECT_ROOT / "models"
ALERTS_ROOT = PROJECT_ROOT / "alerts"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

CLASS_NAMES = {
    0: "Fire",
    1: "Smoke",
    2: "Vapor_Leak",
    3: "Normal",
}
CLASS_NAME_TO_ID = {name: idx for idx, name in CLASS_NAMES.items()}
HAZARD_CLASSES = {"Fire", "Smoke", "Vapor_Leak"}

# ---------------------------------------------------------------------------
# Sub-type classification (post-detection refinement)
# ---------------------------------------------------------------------------
# After YOLO produces a base class, heuristic analysis refines it into a
# sub-type for better situational awareness.

SMOKE_SUB_TYPES = {
    "Black_Smoke",   # Dense, dark combustion smoke — highest danger
    "Gray_Smoke",    # Medium-density smoke — moderate danger
    "White_Smoke",   # Light smoke, could be steam/condensation — lower danger
    "Thin_Haze",     # Very light, translucent haze — lowest danger
}

FIRE_SUB_TYPES = {
    "Active_Blaze",  # Large, bright flames — critical
    "Small_Flame",   # Localized fire — high danger
    "Ember_Glow",    # Smoldering / glowing embers — moderate danger
}

VAPOR_SUB_TYPES = {
    "HTF_Leak",      # Heat Transfer Fluid leak — critical for CSP
    "Steam_Vent",    # Expected steam release — moderate
    "Condensation",  # Benign moisture — low danger
}

ALL_SUB_TYPES = SMOKE_SUB_TYPES | FIRE_SUB_TYPES | VAPOR_SUB_TYPES

# ---------------------------------------------------------------------------
# Severity levels  (0 = informational, 4 = critical)
# ---------------------------------------------------------------------------

SEVERITY_LEVELS = {
    "CRITICAL": 4,   # Immediate evacuation / shutdown
    "HIGH": 3,       # Rapid response required
    "MODERATE": 2,   # Investigate promptly
    "LOW": 1,        # Monitor closely
    "INFO": 0,       # Informational only
}

# Default severity mapping for each sub-type
SUB_TYPE_SEVERITY = {
    # Fire
    "Active_Blaze": "CRITICAL",
    "Small_Flame":  "HIGH",
    "Ember_Glow":   "MODERATE",
    # Smoke
    "Black_Smoke":  "CRITICAL",
    "Gray_Smoke":   "HIGH",
    "White_Smoke":  "MODERATE",
    "Thin_Haze":    "LOW",
    # Vapor
    "HTF_Leak":     "HIGH",
    "Steam_Vent":   "MODERATE",
    "Condensation": "LOW",
}

# Fallback severity for base classes (when sub-type is not determined)
BASE_CLASS_SEVERITY = {
    "Fire":       "HIGH",
    "Smoke":      "MODERATE",
    "Vapor_Leak": "MODERATE",
    "Normal":     "INFO",
}

# ---------------------------------------------------------------------------
# Visualisation colours  (BGR for OpenCV)
# ---------------------------------------------------------------------------

CLASS_COLORS = {
    "Fire": (36, 92, 255),
    "Smoke": (80, 80, 80),
    "Vapor_Leak": (255, 225, 64),
    "Normal": (90, 180, 120),
}

# Richer palette for sub-types
SUB_TYPE_COLORS = {
    # Fire sub-types
    "Active_Blaze": (0, 40, 255),       # Deep red-orange
    "Small_Flame":  (30, 100, 255),     # Orange
    "Ember_Glow":   (60, 140, 200),     # Warm amber
    # Smoke sub-types
    "Black_Smoke":  (30, 30, 30),       # Near-black
    "Gray_Smoke":   (100, 100, 100),    # Medium gray
    "White_Smoke":  (180, 180, 180),    # Light gray
    "Thin_Haze":    (200, 190, 170),    # Very light blue-gray
    # Vapor sub-types
    "HTF_Leak":     (80, 200, 255),     # Bright yellow
    "Steam_Vent":   (220, 210, 160),    # Pale cyan
    "Condensation": (230, 220, 200),    # Near-white
}

# Severity badge colours  (BGR)
SEVERITY_COLORS = {
    "CRITICAL": (0, 0, 220),
    "HIGH":     (0, 80, 255),
    "MODERATE": (0, 180, 255),
    "LOW":      (0, 200, 120),
    "INFO":     (160, 160, 160),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

LABEL_ALIASES = {
    "0": "Fire",
    "1": "Smoke",
    "2": "Vapor_Leak",
    "3": "Normal",
    "background": "Normal",
    "blaze": "Fire",
    "fire": "Fire",
    "flame": "Fire",
    "flames": "Fire",
    "fuego": "Fire",
    "gas": "Vapor_Leak",
    "gas leak": "Vapor_Leak",
    "gas_leak": "Vapor_Leak",
    "leak": "Vapor_Leak",
    "normal": "Normal",
    "no_fire": "Normal",
    "no_smoke": "Normal",
    "safe": "Normal",
    "smoke": "Smoke",
    "smoke plume": "Smoke",
    "steam": "Vapor_Leak",
    "vapor": "Vapor_Leak",
    "vapor leak": "Vapor_Leak",
    "vapor_leak": "Vapor_Leak",
    "vapour": "Vapor_Leak",
    "vapour leak": "Vapor_Leak",
    "vapour_leak": "Vapor_Leak",
}

DEFAULT_CSV_HEADERS = [
    "Timestamp", "Camera", "Class", "SubType", "Severity",
    "Confidence", "SeverityScore", "Image",
]
