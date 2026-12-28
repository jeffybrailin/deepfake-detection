"""Five-point similarity alignment with contextual padding.

The template keeps the face inside the frame instead of cutting at the jaw.
Blending artifacts often sit on that boundary, so a tight crop is the wrong
default. The baseline model was trained on full frames. Callers must not treat
an aligned crop as an improvement for that model.
"""

from __future__ import annotations

import cv2
import numpy as np

from config import FACE_CONTEXT, FACE_CROP_PAD
from src.face_detector import FaceBox

# Image-left eye, image-right eye, nose, image-left mouth, image-right mouth.
# Values are fractions of (width, height). The face does not touch the border.
_TEMPLATE = np.array(
    [
        [0.35, 0.40],
        [0.65, 0.40],
        [0.50, 0.56],
        [0.38, 0.72],
        [0.62, 0.72],
    ],
    dtype=np.float32,
)


def template_points(output_size: tuple[int, int], context: float = FACE_CONTEXT) -> np.ndarray:
    """Return template points in pixels. context > 1 leaves more background."""

    height, width = output_size
    center = np.array([0.5, 0.5], dtype=np.float32)
    scale = max(float(context), 1.0)
    fractions = center + (_TEMPLATE - center) / scale
    return fractions * np.array([width, height], dtype=np.float32)


def ordered_landmarks(landmarks: np.ndarray) -> np.ndarray:
    points = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    eyes = points[:2][np.argsort(points[:2, 0])]
    mouth = points[3:5][np.argsort(points[3:5, 0])]
    return np.vstack([eyes, points[2:3], mouth]).astype(np.float32)


def similarity_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(src, dtype=np.float32),
        np.asarray(dst, dtype=np.float32),
        method=cv2.LMEDS,
    )
    if matrix is None:
        return None
    return matrix.astype(np.float32)


def padded_square_crop(
    image: np.ndarray,
    face: FaceBox,
    output_size: tuple[int, int],
    pad_ratio: float = FACE_CROP_PAD,
) -> np.ndarray:
    height, width = image.shape[:2]
    center_x = face.x + face.width / 2.0
    center_y = face.y + face.height / 2.0
    side = max(face.width, face.height) * (1.0 + 2.0 * pad_ratio)
    x0 = int(round(center_x - side / 2.0))
    y0 = int(round(center_y - side / 2.0))
    x1 = int(round(center_x + side / 2.0))
    y1 = int(round(center_y + side / 2.0))
    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - width)
    pad_bottom = max(0, y1 - height)
    cropped = image[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)]
    if any((pad_left, pad_top, pad_right, pad_bottom)):
        cropped = cv2.copyMakeBorder(
            cropped,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )
    return cv2.resize(
        cropped,
        (output_size[1], output_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def align_face(
    image: np.ndarray,
    face: FaceBox,
    output_size: tuple[int, int] = (224, 224),
    context: float = FACE_CONTEXT,
) -> np.ndarray:
    source = ordered_landmarks(face.landmarks)
    destination = template_points(output_size, context=context)
    matrix = similarity_matrix(source, destination)
    if matrix is None:
        return padded_square_crop(image, face, output_size)
    warped = cv2.warpAffine(
        image,
        matrix,
        (output_size[1], output_size[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if warped.size == 0:
        return padded_square_crop(image, face, output_size)
    return warped
