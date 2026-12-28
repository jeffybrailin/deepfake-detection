"""Load the active Keras model and the preprocessing contract that matches it.

The original deepfake_model.keras file is the default. A candidate model is
used only when DEEPFAKE_MODEL points at it. Loading never rewrites the file.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import (
    ACTIVE_MODEL_PATH,
    BASELINE_VERSION,
    CALIBRATION_PATH,
    DEFAULT_FAKE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MIN_SEGMENT_FRAMES,
    DEFAULT_REAL_THRESHOLD,
    DEFAULT_SEGMENT_FAKE_THRESHOLD,
    METADATA_PATH,
    THRESHOLDS_PATH,
)
from src.calibration import Calibrator, load_calibrator
from src.preprocessing import PreprocessSpec, baseline_spec, reconcile_spec
from src.runtime import configure_tensorflow, import_tensorflow

_LOCK = threading.Lock()
_CACHE: dict = {}
_PREDICT_LOCK = threading.Lock()


@dataclass
class Runtime:
    model: object
    spec: PreprocessSpec
    metadata: dict
    calibrator: Calibrator
    thresholds: dict
    model_path: Path


def metadata_path_for(model_path: Path) -> Path:
    sibling = model_path.with_name(model_path.name.replace(".keras", ".metadata.json"))
    if sibling.exists():
        return sibling
    if model_path.resolve() == ACTIVE_MODEL_PATH.resolve() and METADATA_PATH.exists():
        return METADATA_PATH
    return sibling


def declared_model_fields() -> dict:
    """Identity of the active model without loading its weights."""

    meta = load_metadata()
    return {
        "model_version": meta.get("model_version"),
        "model_input_mode": meta.get("input_mode", "full_image"),
    }


def load_metadata(model_path: Path | None = None) -> dict:
    path = metadata_path_for(Path(model_path or ACTIVE_MODEL_PATH))
    if not path.exists():
        return {
            "model_version": BASELINE_VERSION,
            "input_mode": "full_image",
            "class_mapping": {"REAL": 0, "FAKE": 1},
            "trained": False,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def load_thresholds(model_version: str | None) -> dict:
    fallback = {
        "status": "uncalibrated",
        "model_version": model_version,
        "policy_validated": False,
        "image": {
            "real_threshold": DEFAULT_REAL_THRESHOLD,
            "fake_threshold": DEFAULT_FAKE_THRESHOLD,
        },
        "video": {
            "real_threshold": DEFAULT_REAL_THRESHOLD,
            "fake_threshold": DEFAULT_FAKE_THRESHOLD,
            "segment_fake_threshold": DEFAULT_SEGMENT_FAKE_THRESHOLD,
            "min_segment_frames": DEFAULT_MIN_SEGMENT_FRAMES,
        },
        "warning": "Using the 0.5 training operating point. It was not fit on labeled data.",
    }
    if not THRESHOLDS_PATH.exists():
        return fallback
    try:
        payload = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        fallback["warning"] = "thresholds.json is invalid. Using the 0.5 operating point."
        return fallback
    if model_version and payload.get("model_version") not in {None, model_version}:
        fallback["warning"] = (
            "thresholds.json was fit for a different model version. "
            "It was ignored."
        )
        return fallback
    payload.setdefault("policy_validated", payload.get("status") == "validated")
    return payload


def _is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    head = path.read_text(encoding="utf-8", errors="ignore")
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def load_runtime(model_path: Path | None = None, force: bool = False) -> Runtime:
    path = Path(model_path or ACTIVE_MODEL_PATH)
    with _LOCK:
        cached = _CACHE.get(str(path))
        if cached is not None and not force:
            return cached
        if not path.exists():
            raise FileNotFoundError(
                f"AI model not found at {path}. Train a model or restore model/deepfake_model.keras."
            )
        if _is_lfs_pointer(path):
            raise FileNotFoundError(
                f"{path} is a Git LFS pointer, not a Keras model. Run git lfs pull."
            )
        configure_tensorflow(False)
        tf = import_tensorflow()
        model = tf.keras.models.load_model(path, compile=False)
        metadata = load_metadata(path)
        declared = _spec_from_metadata(metadata)
        spec = reconcile_spec(model, declared)
        runtime = Runtime(
            model=model,
            spec=spec,
            metadata=metadata,
            calibrator=load_calibrator(CALIBRATION_PATH),
            thresholds=load_thresholds(metadata.get("model_version")),
            model_path=path,
        )
        _CACHE[str(path)] = runtime
        return runtime


def _spec_from_metadata(metadata: dict) -> PreprocessSpec | None:
    preprocess = metadata.get("preprocessing")
    if not preprocess:
        return baseline_spec(tuple(metadata.get("input_shape", DEFAULT_IMAGE_SIZE)[:2]))
    size = preprocess.get("image_size") or metadata.get("input_shape") or list(DEFAULT_IMAGE_SIZE)
    return PreprocessSpec(
        image_size=(int(size[0]), int(size[1])),
        color=preprocess.get("color", "RGB"),
        dtype=preprocess.get("dtype", "float32"),
        pixel_min=float(preprocess.get("pixel_min", 0.0)),
        pixel_max=float(preprocess.get("pixel_max", 255.0)),
        scale_mode=preprocess.get("scale_mode", "model_internal"),
        keras_preprocess=preprocess.get("keras_preprocess"),
        internal_rescaling=bool(preprocess.get("internal_rescaling", True)),
        applied_external_normalization=bool(preprocess.get("applied_external_normalization", False)),
    )


def get_runtime() -> Runtime:
    return load_runtime()


def predict_batch(runtime: Runtime, batch: np.ndarray) -> np.ndarray:
    with _PREDICT_LOCK:
        prediction = runtime.model(batch, training=False)
    values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    return values


def runtime_status() -> dict:
    path = Path(ACTIVE_MODEL_PATH)
    pointer = False
    exists = path.exists()
    if exists and path.stat().st_size < 2048:
        pointer = _is_lfs_pointer(path)
    present = exists and not pointer
    metadata = {}
    if metadata_path_for(path).exists() or METADATA_PATH.exists():
        try:
            metadata = load_metadata(path)
        except json.JSONDecodeError:
            metadata = {"error": "metadata_unreadable"}
    loaded = _CACHE.get(str(path)) is not None
    return {
        "status": "ok" if present else "model_missing",
        "model_file_present": present and not pointer,
        "model_is_lfs_pointer": pointer,
        "model_loaded": loaded,
        "model_path": str(path),
        "model_version": metadata.get("model_version"),
        "input_mode": metadata.get("input_mode"),
        "trained": metadata.get("trained"),
        "class_mapping": metadata.get("class_mapping"),
        "preprocessing": metadata.get("preprocessing"),
        "calibration_fitted": load_calibrator().fitted,
    }
