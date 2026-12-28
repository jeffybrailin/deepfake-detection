import json
from pathlib import Path

from config import BASELINE_MODEL_PATH, FAKE_INDEX, METADATA_PATH, REAL_INDEX
from src.decisions import decide_score


def test_code_mapping_matches_training_script():
    assert REAL_INDEX == 0
    assert FAKE_INDEX == 1


def test_metadata_uses_the_same_mapping():
    metadata = json.loads(Path(METADATA_PATH).read_text(encoding="utf-8"))
    assert metadata["class_mapping"] == {"REAL": 0, "FAKE": 1}
    assert metadata["output_activation"] == "sigmoid"
    assert metadata["preprocessing"]["internal_rescaling"] is True
    assert metadata["preprocessing"]["scale_mode"] == "model_internal"
    assert metadata["input_mode"] == "full_image"


def test_saved_model_is_a_keras_archive_not_an_lfs_pointer():
    payload = BASELINE_MODEL_PATH.read_bytes()[:80]
    assert not payload.startswith(b"version https://git-lfs")
    assert payload[:2] == b"PK"
    assert BASELINE_MODEL_PATH.stat().st_size > 1_000_000


def test_sigmoid_at_or_above_half_is_fake_when_thresholds_match():
    assert decide_score(0.5, 0.5, 0.5) == "DEEPFAKE"
    assert decide_score(0.49, 0.5, 0.5) == "REAL"
    assert decide_score(0.2, 0.35, 0.65) == "REAL"
    assert decide_score(0.5, 0.35, 0.65) == "INCONCLUSIVE"
    assert decide_score(0.8, 0.35, 0.65) == "DEEPFAKE"
