"""Opt-in tonal correction for manga scans."""

import cv2
import numpy as np


def _is_color_page(image: np.ndarray) -> bool:
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    return np.count_nonzero(saturation > 45) > saturation.size * 0.05


def apply_auto_levels(
    image: np.ndarray,
    black_pct: float = 1.0,
    white_pct: float = 98.0,
    preserve_color: bool = True,
) -> np.ndarray:
    """Stretch washed-out tones in uint8 grayscale or BGR pages."""
    if not 0.0 <= black_pct < white_pct <= 100.0:
        raise ValueError("Auto-Levels requires 0 <= black_pct < white_pct <= 100.")
    if image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Auto-Levels requires a non-empty uint8 image.")
    if image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3):
        raise ValueError("Auto-Levels requires a grayscale or BGR image.")

    bgr = image.ndim == 3
    if bgr and preserve_color and _is_color_page(image):
        return image

    luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if bgr else image
    black, white = np.percentile(luminance, (black_pct, white_pct))
    if white - black < 20:
        return image

    levels = (np.arange(256) - black) * (255.0 / (white - black))
    lookup = np.clip(np.rint(levels), 0, 255).astype(np.uint8)
    adjusted = cv2.LUT(luminance, lookup)
    return cv2.cvtColor(adjusted, cv2.COLOR_GRAY2BGR) if bgr else adjusted
