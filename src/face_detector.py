"""YuNet face detection with usability checks.

OpenCV YuNet is the detector because it ships landmarks, runs on CPU, and does
not add a TensorFlow, MediaPipe, or MTCNN install. A failed quality check is a
reason to abstain. It is not evidence that a face is synthetic.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

from config import (
    FACE_SCORE_THRESHOLD,
    MAX_BRIGHTNESS,
    MAX_YAW_PROXY,
    MIN_BLUR_VARIANCE,
    MIN_BRIGHTNESS,
    MIN_FACE_SIZE,
    YUNET_INPUT_MAX_SIDE,
    YUNET_PATH,
)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

_DETECTOR = None
_LOCK = threading.Lock()


@dataclass
class FaceBox:
    x: float
    y: float
    width: float
    height: float
    score: float
    landmarks: np.ndarray
    blur: float
    brightness: float
    yaw_proxy: float
    roll_degrees: float
    usable: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "box": [
                round(float(self.x), 2),
                round(float(self.y), 2),
                round(float(self.width), 2),
                round(float(self.height), 2),
            ],
            "detector_score": round(float(self.score), 4),
            "usable": bool(self.usable),
            "blur_variance": None if self.blur is None else round(float(self.blur), 2),
            "brightness": None if self.brightness is None else round(float(self.brightness), 2),
            "yaw_proxy": None if self.yaw_proxy is None else round(float(self.yaw_proxy), 4),
            "roll_degrees": None if self.roll_degrees is None else round(float(self.roll_degrees), 2),
            "warnings": list(self.warnings),
            "model_score": None,
            "used_for_decision": False,
        }


class FaceDetectorUnavailable(RuntimeError):
    pass


def ensure_yunet(path: Path | None = None) -> Path:
    destination = Path(path or YUNET_PATH)
    if destination.exists() and destination.stat().st_size > 10000:
        head = destination.read_bytes()[:30]
        if head.startswith(b"version https://git-lfs"):
            raise FaceDetectorUnavailable(
                f"{destination} is a Git LFS pointer, not the YuNet ONNX file."
            )
        if head.startswith(b"<!DOCTYPE") or head.lower().startswith(b"<html"):
            raise FaceDetectorUnavailable(
                f"{destination} is an HTML page, not the YuNet ONNX file."
            )
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        urlretrieve(YUNET_URL, destination)
    except Exception as error:
        raise FaceDetectorUnavailable(
            f"Could not download YuNet from {YUNET_URL}: {error}"
        ) from error
    return destination


def _create_detector(path: Path, width: int, height: int):
    if hasattr(cv2, "FaceDetectorYN"):
        return cv2.FaceDetectorYN.create(
            str(path),
            "",
            (width, height),
            FACE_SCORE_THRESHOLD,
            0.3,
            5000,
        )
    if hasattr(cv2, "FaceDetectorYN_create"):
        return cv2.FaceDetectorYN_create(
            str(path),
            "",
            (width, height),
            FACE_SCORE_THRESHOLD,
            0.3,
            5000,
        )
    raise FaceDetectorUnavailable(
        "This OpenCV build has no FaceDetectorYN. Install opencv-python>=4.8."
    )


def get_detector():
    global _DETECTOR
    with _LOCK:
        if _DETECTOR is None:
            path = ensure_yunet()
            _DETECTOR = _create_detector(path, 320, 320)
        return _DETECTOR


def blur_variance(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pose_from_landmarks(landmarks: np.ndarray) -> tuple[float, float]:
    """Return a yaw proxy and absolute eye-line roll in degrees.

    YuNet order is right eye, left eye, nose, right mouth, left mouth.
    Eyes and mouth corners are sorted by image x so a mirrored face still
    gets a stable left-to-right template.
    """

    points = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    eyes = points[:2][np.argsort(points[:2, 0])]
    nose = points[2]
    left_distance = float(np.linalg.norm(eyes[0] - nose))
    right_distance = float(np.linalg.norm(eyes[1] - nose))
    yaw = abs(left_distance - right_distance) / (left_distance + right_distance + 1e-6)
    roll = abs(
        float(
            np.degrees(
                np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])
            )
        )
    )
    return yaw, roll


def assess_face(image_bgr: np.ndarray, raw: np.ndarray) -> FaceBox:
    height, width = image_bgr.shape[:2]
    x, y, box_w, box_h = [float(value) for value in raw[:4]]
    landmarks = np.asarray(raw[4:14], dtype=np.float32).reshape(5, 2)
    score = float(raw[14])
    x0 = int(np.clip(np.floor(x), 0, width - 1))
    y0 = int(np.clip(np.floor(y), 0, height - 1))
    x1 = int(np.clip(np.ceil(x + box_w), x0 + 1, width))
    y1 = int(np.clip(np.ceil(y + box_h), y0 + 1, height))
    crop = image_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else np.zeros((1, 1), np.uint8)
    blur = blur_variance(gray)
    brightness = float(gray.mean()) if gray.size else 0.0
    yaw, roll = pose_from_landmarks(landmarks)
    warnings: list[str] = []
    if box_w < MIN_FACE_SIZE or box_h < MIN_FACE_SIZE:
        warnings.append("face_below_minimum_resolution")
    if blur < MIN_BLUR_VARIANCE:
        warnings.append("face_too_blurry")
    if brightness < MIN_BRIGHTNESS or brightness > MAX_BRIGHTNESS:
        warnings.append("extreme_lighting")
    if yaw > MAX_YAW_PROXY:
        warnings.append("extreme_pose")
    if score < FACE_SCORE_THRESHOLD + 0.15:
        warnings.append("low_detector_score_or_possible_occlusion")
    usable = not any(
        warning in warnings
        for warning in (
            "face_below_minimum_resolution",
            "face_too_blurry",
            "extreme_lighting",
            "extreme_pose",
        )
    )
    return FaceBox(
        x=x,
        y=y,
        width=box_w,
        height=box_h,
        score=score,
        landmarks=landmarks,
        blur=blur,
        brightness=brightness,
        yaw_proxy=yaw,
        roll_degrees=roll,
        usable=usable,
        warnings=warnings,
    )


def detect_faces(image_bgr: np.ndarray) -> list[FaceBox]:
    if image_bgr is None or image_bgr.size == 0:
        return []
    height, width = image_bgr.shape[:2]
    scale = 1.0
    longest = max(height, width)
    if longest > YUNET_INPUT_MAX_SIDE:
        scale = YUNET_INPUT_MAX_SIDE / float(longest)
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    view = image_bgr
    if scale != 1.0:
        view = cv2.resize(image_bgr, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    detector = get_detector()
    with _LOCK:
        detector.setInputSize((view.shape[1], view.shape[0]))
        _, faces = detector.detect(view)
    if faces is None or len(faces) == 0:
        return []
    inverse = 1.0 / scale
    boxes: list[FaceBox] = []
    for raw in faces:
        adjusted = np.array(raw, dtype=np.float32, copy=True)
        adjusted[:14] *= inverse
        boxes.append(assess_face(image_bgr, adjusted))
    boxes.sort(key=lambda face: face.width * face.height, reverse=True)
    return boxes
