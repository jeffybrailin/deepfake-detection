"""Experimental forensic measurements.

These numbers describe frequency energy and residual texture. They are not a
classifier. Blur, lighting, compression, and asymmetry must not be treated as
proof of manipulation. Nothing in the decision path reads this module.
"""

from __future__ import annotations

import cv2
import numpy as np


def forensic_summary(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.abs(spectrum)
    height, width = magnitude.shape
    center_y, center_x = height // 2, width // 2
    radius = max(1, min(height, width) // 8)
    yy, xx = np.ogrid[:height, :width]
    low_mask = (yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius ** 2
    low = float(magnitude[low_mask].sum())
    high = float(magnitude[~low_mask].sum())
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = np.abs(gray - blurred)
    return {
        "used_for_decision": False,
        "high_frequency_ratio": high / (low + high + 1e-6),
        "residual_mean_abs": float(residual.mean()),
        "note": (
            "Experimental measurements only. Blur, lighting, texture, "
            "compression, metadata, and facial asymmetry are not classified as deepfakes."
        ),
    }
