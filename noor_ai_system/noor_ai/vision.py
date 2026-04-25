from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional production dependency
    YOLO = None


class ProductVisionAnalyzer:
    """YOLOv8 product detection and shelf intelligence feature extraction."""

    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        self.model_name = model_name
        self.model = YOLO(model_name) if YOLO is not None else None

    def analyze(self, image_path: Path) -> Dict[str, Any]:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        if self.model is None:
            return self._fallback_analysis(path)

        results = self.model(str(path), verbose=False)
        objects: List[Dict[str, Any]] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                xyxy = box.xyxy.cpu().numpy()[0].tolist()
                class_id = int(box.cls.cpu().numpy()[0])
                confidence = float(box.conf.cpu().numpy()[0])
                objects.append(
                    {
                        "label": names.get(class_id, str(class_id)),
                        "confidence": confidence,
                        "bbox_xyxy": xyxy,
                        "center": [(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2],
                        "area": max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])),
                    }
                )

        return {"objects": objects, "features": self.extract_features(objects, path)}

    def extract_features(self, objects: List[Dict[str, Any]], image_path: Path) -> Dict[str, Any]:
        width, height = Image.open(image_path).size
        image_area = max(1, width * height)
        product_count = len(objects)
        coverage = float(sum(item["area"] for item in objects) / image_area)
        labels = [item["label"] for item in objects]
        label_counts = {label: labels.count(label) for label in sorted(set(labels))}
        center_bias = self._center_bias(objects, width, height)

        return {
            "product_presence": product_count > 0,
            "product_count": product_count,
            "shelf_coverage": coverage,
            "label_counts": label_counts,
            "center_bias": center_bias,
            "competition_index": max(0, len(label_counts) - 1),
            "dominant_label": max(label_counts, key=label_counts.get) if label_counts else None,
        }

    def recommendations(self, features: Dict[str, Any]) -> List[str]:
        recommendations = []
        if not features.get("product_presence"):
            recommendations.append("Aucun produit detecte: verifier la disponibilite en rayon ou la qualite de l'image.")
        if features.get("shelf_coverage", 0) < 0.08:
            recommendations.append("Visibilite faible: augmenter le facing ou repositionner le produit.")
        if features.get("competition_index", 0) > 2:
            recommendations.append("Concurrence visuelle elevee: renforcer la promotion ou le placement.")
        if not recommendations:
            recommendations.append("Presence produit correcte: surveiller l'impact sur les ventes et le stock.")
        return recommendations

    def _fallback_analysis(self, image_path: Path) -> Dict[str, Any]:
        image = Image.open(image_path).convert("RGB")
        arr = np.asarray(image)
        contrast = float(arr.std())
        brightness = float(arr.mean())
        features = {
            "product_presence": contrast > 12.0,
            "product_count": 0,
            "shelf_coverage": 0.0,
            "label_counts": {},
            "center_bias": 0.0,
            "competition_index": 0,
            "dominant_label": None,
            "fallback_brightness": brightness,
            "fallback_contrast": contrast,
        }
        return {"objects": [], "features": features}

    @staticmethod
    def _center_bias(objects: List[Dict[str, Any]], width: int, height: int) -> float:
        if not objects:
            return 0.0
        center = np.array([width / 2, height / 2])
        diagonal = float(np.linalg.norm(center))
        distances = []
        for item in objects:
            distances.append(np.linalg.norm(np.array(item["center"]) - center) / diagonal)
        return float(1.0 - np.mean(distances))
