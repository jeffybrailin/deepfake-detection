from pathlib import Path

import cv2
import numpy as np
import pytest

from src.face_detector import FaceBox, detect_faces
from src.image_detector import predict_image_array, predict_image_path
from src.preprocessing import baseline_spec


class _Model:
    def __init__(self, score):
        self.score = score
        self.calls = 0

    def __call__(self, batch, training=False):
        assert training is False
        self.calls += 1
        value = np.full((len(batch), 1), self.score, dtype=np.float32)
        return value


class _Calibrator:
    fitted = False
    score_type = "uncalibrated_model_score"

    def apply(self, probability):
        return float(probability)


class _Runtime:
    def __init__(self, score=0.2, input_mode="full_image"):
        self.model = _Model(score)
        self.spec = baseline_spec()
        self.metadata = {
            "model_version": "test-runtime",
            "input_mode": input_mode,
            "class_mapping": {"REAL": 0, "FAKE": 1},
        }
        self.calibrator = _Calibrator()
        self.thresholds = {
            "status": "uncalibrated",
            "policy_validated": False,
            "image": {"real_threshold": 0.5, "fake_threshold": 0.5},
            "video": {"real_threshold": 0.5, "fake_threshold": 0.5},
        }
        self.model_path = Path("unused")


def _face():
    return FaceBox(
        x=10,
        y=10,
        width=80,
        height=80,
        score=0.99,
        landmarks=np.array([[20, 30], [70, 30], [45, 50], [30, 70], [60, 70]], dtype=np.float32),
        blur=100,
        brightness=120,
        yaw_proxy=0.05,
        roll_degrees=1,
        usable=True,
        warnings=[],
    )


def test_invalid_image(tmp_path):
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"this is not an image")
    result = predict_image_path(str(path))
    assert result["result"] == "INVALID_MEDIA"
    assert result["model_score"] is None


def test_no_face_does_not_call_the_model(monkeypatch):
    monkeypatch.setattr("src.image_detector.detect_faces", lambda image: [])

    def fail():
        raise AssertionError("the classifier must not run when no face is present")

    monkeypatch.setattr("src.image_detector.get_runtime", fail)
    image = np.full((128, 128, 3), 40, dtype=np.uint8)
    result = predict_image_array(image)
    assert result["result"] == "NO_FACE"
    assert "not classified as real" in result["message"].lower() or "not classified as real" in result["message"]


def test_unusable_faces_are_insufficient_evidence(monkeypatch):
    face = _face()
    face.usable = False
    face.warnings = ["face_too_blurry"]
    monkeypatch.setattr("src.image_detector.detect_faces", lambda image: [face])
    image = np.full((128, 128, 3), 80, dtype=np.uint8)
    result = predict_image_array(image)
    assert result["result"] == "INSUFFICIENT_EVIDENCE"


def test_full_frame_score_and_repeatability(monkeypatch):
    monkeypatch.setattr("src.image_detector.detect_faces", lambda image: [_face()])
    runtime = _Runtime(0.2)
    image = np.full((160, 150, 3), 90, dtype=np.uint8)
    first = predict_image_array(image, runtime=runtime)
    second = predict_image_array(image, runtime=runtime)
    assert first["result"] == "REAL"
    assert first["score_type"] == "uncalibrated_model_score"
    assert first["model_score"] == pytest.approx(0.2)
    assert first["calibrated_probability"] is None
    assert first["decision_basis"] == "full_frame_after_face_gate"
    assert first["faces"][0]["used_for_decision"] is False
    assert second["model_score"] == first["model_score"]
    assert 0.0 <= first["model_score"] <= 1.0


def test_high_score_is_deepfake_without_claiming_confidence(monkeypatch):
    monkeypatch.setattr("src.image_detector.detect_faces", lambda image: [_face()])
    result = predict_image_array(np.zeros((140, 140, 3), np.uint8), runtime=_Runtime(0.91))
    assert result["result"] == "DEEPFAKE"
    assert "uncalibrated model score" in result["message"]


def test_blank_image_has_no_yunet_face():
    image = np.full((240, 240, 3), 25, dtype=np.uint8)
    assert detect_faces(image) == []


def test_baseline_contract_when_tensorflow_is_installed():
    pytest.importorskip("tensorflow")
    from src.model_registry import get_runtime, predict_batch
    from src.preprocessing import prepare_model_input

    runtime = get_runtime()
    assert runtime.spec.internal_rescaling is True
    assert runtime.spec.scale_mode == "model_internal"
    white = np.full((224, 224, 3), 255, dtype=np.uint8)
    white_batch = prepare_model_input(white, runtime.spec)
    assert float(white_batch.max()) > 200
    textured = np.random.default_rng(0).integers(0, 256, (96, 80, 3), dtype=np.uint8)
    batch = prepare_model_input(textured, runtime.spec)
    assert float(batch.max()) > 200
    first = predict_batch(runtime, batch)
    second = predict_batch(runtime, batch)
    assert np.allclose(first, second)
    assert np.isfinite(first).all()
    assert 0.0 <= float(first[0]) <= 1.0
    legacy = np.expand_dims(batch[0] / 255.0, 0).astype(np.float32)
    legacy_score = predict_batch(runtime, legacy)
    assert abs(float(first[0]) - float(legacy_score[0])) > 0.05
