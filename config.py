"""Runtime configuration for training, evaluation, and inference.

Thresholds shipped in this repository are the balanced binary-cross-entropy
operating point (0.5). They are not calibrated confidence cutoffs. Fitted
thresholds belong in model/thresholds.json after calibrate.py runs on a
validation split.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "model"
BASELINE_MODEL_PATH = MODEL_DIR / "deepfake_model.keras"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
THRESHOLDS_PATH = MODEL_DIR / "thresholds.json"
CALIBRATION_PATH = MODEL_DIR / "calibration_parameters.json"
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
CANDIDATE_DIR = MODEL_DIR / "checkpoints"
REPORTS_DIR = ROOT / "reports"
UPLOAD_DIR = ROOT / "uploads"

# Positive class is FAKE, matching train_model.py class_names=["REAL", "FAKE"]
# with label_mode="binary". This mapping is defined by that script. It is not
# stored inside the .keras weights.
CLASS_NAMES = ("REAL", "FAKE")
REAL_INDEX = 0
FAKE_INDEX = 1

DEFAULT_IMAGE_SIZE = (224, 224)
BASELINE_VERSION = "baseline-cnn-keras3.15.1-20261206"

# Unvalidated operating point implied by balanced binary cross-entropy.
# Not a measured false-positive or false-negative target.
DEFAULT_REAL_THRESHOLD = 0.5
DEFAULT_FAKE_THRESHOLD = 0.5
# Partial-video segment rule. Engineering default, not fit on labeled video.
DEFAULT_SEGMENT_FAKE_THRESHOLD = 0.65
DEFAULT_MIN_SEGMENT_FRAMES = 3

MAX_CONTENT_LENGTH = 100 * 1024 * 1024
MAX_VIDEO_SECONDS = float(os.environ.get("MAX_VIDEO_SECONDS", "180"))
MAX_VIDEO_SIDE = int(os.environ.get("MAX_VIDEO_SIDE", "1280"))
VIDEO_SAMPLE_FPS = float(os.environ.get("VIDEO_SAMPLE_FPS", "2"))
MAX_SAMPLED_FRAMES = int(os.environ.get("MAX_SAMPLED_FRAMES", "32"))
MIN_USABLE_VIDEO_FRAMES = 1

# Face gate. These are usability filters, not deepfake evidence.
MIN_FACE_SIZE = int(os.environ.get("MIN_FACE_SIZE", "64"))
FACE_SCORE_THRESHOLD = float(os.environ.get("FACE_SCORE_THRESHOLD", "0.6"))
MIN_BLUR_VARIANCE = float(os.environ.get("MIN_BLUR_VARIANCE", "15"))
MIN_BRIGHTNESS = float(os.environ.get("MIN_BRIGHTNESS", "20"))
MAX_BRIGHTNESS = float(os.environ.get("MAX_BRIGHTNESS", "245"))
MAX_YAW_PROXY = float(os.environ.get("MAX_YAW_PROXY", "0.55"))
FACE_CONTEXT = float(os.environ.get("FACE_CONTEXT", "1.2"))
FACE_CROP_PAD = float(os.environ.get("FACE_CROP_PAD", "0.35"))
YUNET_INPUT_MAX_SIDE = 1280

# Training defaults. Override with environment variables or CLI flags.
SEED = int(os.environ.get("SEED", "42"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
STAGE1_EPOCHS = int(os.environ.get("STAGE1_EPOCHS", "8"))
STAGE2_EPOCHS = int(os.environ.get("STAGE2_EPOCHS", "40"))
STAGE1_LR = float(os.environ.get("STAGE1_LR", "0.001"))
STAGE2_LR = float(os.environ.get("STAGE2_LR", "0.00001"))
UNFREEZE_LAYERS = int(os.environ.get("UNFREEZE_LAYERS", "30"))
EARLY_STOP_PATIENCE = int(os.environ.get("EARLY_STOP_PATIENCE", "5"))
TRAIN_SPLIT = (0.70, 0.15, 0.15)

ACTIVE_MODEL_PATH = Path(
    os.environ.get("DEEPFAKE_MODEL", str(BASELINE_MODEL_PATH))
)
if not ACTIVE_MODEL_PATH.is_absolute():
    ACTIVE_MODEL_PATH = ROOT / ACTIVE_MODEL_PATH


def ensure_runtime_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
