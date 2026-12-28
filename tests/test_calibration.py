import json

import numpy as np
import pytest

from config import CALIBRATION_PATH, THRESHOLDS_PATH
from src.calibration import (
    Calibrator,
    brier_score,
    expected_calibration_error,
    fit_platt,
    fit_temperature,
)
from src.metrics import classification_metrics, select_decision_band, select_threshold


def test_shipped_calibration_is_explicitly_unavailable():
    payload = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    calibrator = Calibrator(payload)
    assert calibrator.fitted is False
    assert calibrator.score_type == "uncalibrated_model_score"
    assert calibrator.apply(0.25) == pytest.approx(0.25)


def test_shipped_thresholds_are_not_marked_validated():
    payload = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    assert payload["status"] == "uncalibrated"
    assert payload["policy_validated"] is False


def test_temperature_above_one_softens_overconfident_scores():
    probabilities = np.array([0.99, 0.01, 0.99, 0.01])
    labels = np.array([1, 0, 0, 1])
    temperature = fit_temperature(probabilities, labels)
    assert temperature > 1.0
    calibrator = Calibrator({"status": "fitted", "method": "temperature", "temperature": temperature})
    softened = calibrator.apply(0.99)
    assert 0.5 < softened < 0.99


def test_ece_of_perfect_scores_is_zero():
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0, 0, 1, 1])
    assert expected_calibration_error(probabilities, labels) == pytest.approx(0.0, abs=1e-6)
    assert brier_score(probabilities, labels) == pytest.approx(0.0, abs=1e-6)


def test_platt_separates_a_shifted_score():
    probabilities = np.concatenate([np.full(20, 0.2), np.full(20, 0.8)])
    labels = np.concatenate([np.zeros(20), np.ones(20)])
    payload = fit_platt(probabilities, labels)
    calibrator = Calibrator({"status": "fitted", "method": "platt", **payload})
    assert calibrator.apply(0.8) > calibrator.apply(0.2)


def test_metrics_report_errors_without_hiding_them():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    metrics = classification_metrics(labels, scores, threshold=0.5)
    assert metrics["false_positive_rate"] == pytest.approx(0.5)
    assert metrics["false_negative_rate"] == pytest.approx(0.5)
    assert metrics["samples"] == 4


def test_decision_band_abstains_only_when_the_gap_stays_small():
    scores = np.concatenate([np.full(8, 0.05), np.full(2, 0.60), np.full(2, 0.40), np.full(8, 0.95)])
    labels = np.concatenate([np.zeros(10), np.ones(10)])
    chosen = select_decision_band(scores, labels, max_error=0.05, max_abstention=0.40)
    assert chosen["band"] is True
    assert chosen["abstention_rate"] <= 0.40
    assert chosen["accepted_real_error"] <= 0.05
    assert chosen["accepted_fake_error"] <= 0.05
    assert chosen["real_threshold"] < chosen["fake_threshold"]


def test_decision_band_is_not_used_when_one_threshold_is_already_accurate():
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    chosen = select_decision_band(scores, labels, max_error=0.05, max_abstention=0.40)
    assert chosen["band"] is False
    assert chosen["real_threshold"] == pytest.approx(chosen["fake_threshold"])
    assert chosen["criterion"] == "single_threshold_meets_global_error_caps"


def test_threshold_selection_can_meet_a_false_positive_cap():
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1, 1])
    chosen = select_threshold(scores, labels, max_fpr=0.0)
    assert chosen["false_positive_rate"] <= 0.0
    assert chosen["threshold"] > 0.3
