"""Image and video loading. EXIF orientation is applied to still images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}


def load_image_bgr(path: str | Path) -> np.ndarray | None:
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError

        try:
            with Image.open(file_path) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")
                rgb = np.asarray(image)
        except (UnidentifiedImageError, OSError, ValueError):
            return None
    except ImportError:
        rgb = None
    if rgb is None:
        bgr = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        return bgr if bgr is not None and bgr.size else None
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def open_video(path: str | Path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    return capture
