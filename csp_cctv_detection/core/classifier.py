from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# We import PyTorch for the hybrid CNN/ViT architecture.
# If torch is not installed, we fallback gracefully.
try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class HybridSecondaryClassifier:
    """
    Secondary Deep Learning classifier (MobileNetV3 / ResNet) to predict the exact 
    sub-type of Fire, Smoke, or Vapor leaks from cropped bounding boxes.
    """

    SUB_TYPES = [
        "Black_Smoke", "Gray_Smoke", "White_Smoke", "Thin_Haze",
        "Active_Blaze", "Small_Flame", "Ember_Glow",
        "HTF_Leak", "Steam_Vent", "Condensation"
    ]

    def __init__(self, model_path: Optional[str] = None, device: str = "cpu") -> None:
        self.device_name = device
        self.is_trained = False
        self.model = None
        self.transform = None

        if TORCH_AVAILABLE:
            self.device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
            self._init_model(model_path)
        else:
            logging.warning("PyTorch not installed. Hybrid Secondary Classifier will use heuristic fallback only.")

    def _init_model(self, model_path: Optional[str]) -> None:
        try:
            # We use MobileNetV3 Small as an edge-optimized highly performant classifier
            self.model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            num_features = self.model.classifier[3].in_features
            self.model.classifier[3] = nn.Linear(num_features, len(self.SUB_TYPES))

            if model_path and Path(model_path).exists():
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.is_trained = True
                logging.info(f"Loaded secondary CNN weights from {model_path}")
            else:
                logging.warning("Secondary CNN weights not found. Architecture initialized but using fallback logic.")

            self.model.to(self.device)
            self.model.eval()

            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        except Exception as e:
            logging.error(f"Failed to initialize PyTorch model: {e}")
            self.model = None

    def predict(self, roi_bgr: np.ndarray, base_class: str, roi_features: Dict[str, float]) -> str:
        """
        Predict the sub-type using the CNN if trained, otherwise fall back to 
        the advanced heuristics for immediate high-performance out-of-the-box.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return self._heuristic_fallback(base_class, roi_features)

        if self.is_trained and self.model is not None:
            roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            try:
                tensor = self.transform(roi_rgb).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    outputs = self.model(tensor)
                    _, predicted = torch.max(outputs, 1)
                    predicted_class = self.SUB_TYPES[predicted.item()]
                
                # Sanity check: Ensure predicted class aligns with base YOLO class
                if self._is_compatible(base_class, predicted_class):
                    return predicted_class
            except Exception as e:
                logging.error(f"CNN prediction failed: {e}")

        # Fallback to OpenCV advanced heuristics
        return self._heuristic_fallback(base_class, roi_features)

    def _is_compatible(self, base_class: str, sub_type: str) -> bool:
        if base_class == "Fire" and sub_type in {"Active_Blaze", "Small_Flame", "Ember_Glow"}: return True
        if base_class == "Smoke" and sub_type in {"Black_Smoke", "Gray_Smoke", "White_Smoke", "Thin_Haze"}: return True
        if base_class == "Vapor_Leak" and sub_type in {"HTF_Leak", "Steam_Vent", "Condensation"}: return True
        return False

    def _heuristic_fallback(self, base_class: str, features: Dict[str, float]) -> str:
        if base_class == "Smoke":
            return self._smoke_fallback(features)
        elif base_class == "Fire":
            return self._fire_fallback(features)
        elif base_class == "Vapor_Leak":
            return self._vapor_fallback(features)
        return "Unknown"

    def _smoke_fallback(self, features: Dict[str, float]) -> str:
        if features.get("darkness", 0) > 0.55 and features.get("dark_pixel_ratio", 0) > 0.45: return "Black_Smoke"
        if features.get("mean_value", 0) > 170 and features.get("low_sat_ratio", 0) > 0.6: return "White_Smoke"
        if features.get("edge_density", 0) < 0.06 and features.get("low_sat_ratio", 0) > 0.5: return "Thin_Haze"
        return "Gray_Smoke"

    def _fire_fallback(self, features: Dict[str, float]) -> str:
        if features.get("red_ratio", 0) > 0.15 and features.get("motion", 0) > 0.8: return "Active_Blaze"
        if features.get("warm_pixel_ratio", 0) > 0.2 and features.get("motion", 0) < 0.6: return "Ember_Glow"
        return "Small_Flame"

    def _vapor_fallback(self, features: Dict[str, float]) -> str:
        hm = features.get("horizontal_motion", 0)
        vm = features.get("vertical_motion", 0)
        if features.get("warm_pixel_ratio", 0) > 0.08 and hm > abs(vm) * 0.8: return "HTF_Leak"
        if features.get("whiteness", 0) > 0.75 and features.get("motion", 0) < 0.4: return "Condensation"
        return "Steam_Vent"
