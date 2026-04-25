"""Albumentations recipes for CSP CCTV training data."""

from __future__ import annotations

import albumentations as A


def get_train_augmentations() -> A.Compose:
    """Create robust augmentations for harsh outdoor CSP conditions."""
    return A.Compose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=0.25,
                contrast_limit=0.2,
                p=0.8,
            ),
            A.RandomFog(fog_coef_lower=0.05, fog_coef_upper=0.2, alpha_coef=0.08, p=0.25),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.MotionBlur(blur_limit=5, p=0.15),
            A.Rotate(limit=8, border_mode=0, p=0.35),
            A.RandomGamma(gamma_limit=(70, 130), p=0.35),
            A.CLAHE(clip_limit=4.0, p=0.2),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
    )


def get_val_augmentations() -> A.Compose:
    """Validation uses only deterministic normalization."""
    return A.Compose([], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))
