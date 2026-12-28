"""Training-only augmentations that imitate capture and compression.

Validation and test images must not pass through this module. The same
functions are applied to both classes. Extreme warps are intentionally absent:
they can erase the compression and blending traces a detector is supposed to see.
"""

from __future__ import annotations

import cv2
import numpy as np


def _clip_uint(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def augment_rgb(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return an augmented RGB uint8 image of the same shape."""

    if image.dtype != np.uint8:
        working = _clip_uint(image)
    else:
        working = image.copy()

    if rng.random() < 0.5:
        working = np.ascontiguousarray(np.fliplr(working))

    if rng.random() < 0.7:
        angle = float(rng.uniform(-8.0, 8.0))
        height, width = working.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        working = cv2.warpAffine(
            working,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    if rng.random() < 0.8:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-18.0, 18.0))
        working = _clip_uint(working.astype(np.float32) * alpha + beta)

    if rng.random() < 0.5:
        hsv = cv2.cvtColor(working, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = np.mod(hsv[:, :, 0] + rng.uniform(-6.0, 6.0), 180)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.9, 1.1), 0, 255)
        working = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if rng.random() < 0.7:
        quality = int(rng.integers(40, 96))
        encoded, buffer = cv2.imencode(
            ".jpg",
            cv2.cvtColor(working, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if encoded:
            decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if decoded is not None and decoded.shape == working.shape:
                working = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    if rng.random() < 0.4:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), working.shape)
        working = _clip_uint(working.astype(np.float32) + noise)

    if rng.random() < 0.3:
        kernel = int(rng.choice([3, 5]))
        working = cv2.GaussianBlur(working, (kernel, kernel), 0)

    if rng.random() < 0.35:
        working = _clip_uint(working.astype(np.float32) * float(rng.uniform(0.35, 0.7)))

    if rng.random() < 0.4:
        quality = int(rng.integers(28, 62))
        encoded, buffer = cv2.imencode(
            ".jpg",
            cv2.cvtColor(working, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if encoded:
            decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if decoded is not None and decoded.shape == working.shape:
                working = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    if rng.random() < 0.4:
        scale = float(rng.uniform(0.55, 0.85))
        height, width = working.shape[:2]
        small = cv2.resize(
            working,
            (max(8, int(width * scale)), max(8, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        working = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.5:
        height, width = working.shape[:2]
        crop = float(rng.uniform(0.88, 0.98))
        new_h = max(8, int(height * crop))
        new_w = max(8, int(width * crop))
        y0 = int(rng.integers(0, height - new_h + 1))
        x0 = int(rng.integers(0, width - new_w + 1))
        cropped = working[y0 : y0 + new_h, x0 : x0 + new_w]
        working = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)

    if working.shape != image.shape:
        working = cv2.resize(
            working,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return working
