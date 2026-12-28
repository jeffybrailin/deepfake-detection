"""Probability calibration. An unfitted calibrator leaves the score unchanged.

Temperature, Platt, and isotonic fits belong on a validation split. This module
does not read the test split and does not invent a temperature.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import CALIBRATION_PATH


def _logits(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    bins: int = 10,
) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
        else:
            mask = (probabilities >= edges[index]) & (probabilities < edges[index + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        accuracy = float(labels[mask].mean())
        confidence = float(probabilities[mask].mean())
        error += (count / len(probabilities)) * abs(accuracy - confidence)
    return float(error)


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean((probabilities - labels) ** 2))


def reliability_curve(
    probabilities: np.ndarray,
    labels: np.ndarray,
    bins: int = 10,
) -> list[dict]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        if index == bins - 1:
            mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
        else:
            mask = (probabilities >= edges[index]) & (probabilities < edges[index + 1])
        count = int(mask.sum())
        rows.append(
            {
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": count,
                "mean_score": None if count == 0 else float(probabilities[mask].mean()),
                "fraction_positive": None if count == 0 else float(labels[mask].mean()),
            }
        )
    return rows


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    logits = _logits(np.asarray(probabilities))
    labels = np.asarray(labels, dtype=np.float64)
    best_temperature = 1.0
    best_loss = float("inf")
    for temperature in np.linspace(0.05, 10.0, 200):
        probs = np.clip(_sigmoid(logits / temperature), 1e-6, 1.0 - 1e-6)
        loss = -np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs))
        if loss < best_loss:
            best_loss = float(loss)
            best_temperature = float(temperature)
    return best_temperature


def fit_platt(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression

    logits = _logits(np.asarray(probabilities)).reshape(-1, 1)
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        raise ValueError("Platt scaling needs both classes.")
    model = LogisticRegression(solver="lbfgs")
    model.fit(logits, labels)
    return {
        "coefficient": float(model.coef_.reshape(-1)[0]),
        "intercept": float(model.intercept_.reshape(-1)[0]),
    }


def fit_isotonic(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    from sklearn.isotonic import IsotonicRegression

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(probabilities) < 50:
        raise ValueError("Isotonic regression needs at least 50 validation scores.")
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(probabilities, labels)
    return {
        "x": [float(value) for value in model.X_thresholds_],
        "y": [float(value) for value in model.y_thresholds_],
    }


class Calibrator:
    def __init__(self, payload: dict | None = None):
        self.payload = payload or {"status": "unavailable", "method": None}

    @property
    def fitted(self) -> bool:
        return self.payload.get("status") == "fitted"

    @property
    def score_type(self) -> str:
        if self.fitted:
            return "calibrated_probability"
        return "uncalibrated_model_score"

    def apply(self, probability: float) -> float:
        if not self.fitted or probability is None or not np.isfinite(probability):
            return float(probability)
        method = self.payload.get("method")
        probability = float(np.clip(probability, 1e-6, 1.0 - 1e-6))
        if method == "temperature":
            temperature = float(self.payload["temperature"])
            logit = float(_logits(np.array([probability]))[0])
            return float(_sigmoid(np.array([logit / temperature]))[0])
        if method == "platt":
            logit = float(_logits(np.array([probability]))[0])
            value = self.payload["coefficient"] * logit + self.payload["intercept"]
            return float(_sigmoid(np.array([value]))[0])
        if method == "isotonic":
            return float(np.interp(probability, self.payload["x"], self.payload["y"]))
        return probability

    def apply_many(self, probabilities: np.ndarray) -> np.ndarray:
        return np.array([self.apply(value) for value in np.asarray(probabilities)], dtype=np.float64)


def load_calibrator(path: Path | None = None) -> Calibrator:
    file_path = Path(path or CALIBRATION_PATH)
    if not file_path.exists():
        return Calibrator({"status": "unavailable", "method": None})
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return Calibrator({"status": "unavailable", "method": None, "error": "invalid_json"})
    if payload.get("status") != "fitted":
        return Calibrator(payload)
    return Calibrator(payload)


def save_calibration(payload: dict, path: Path | None = None) -> Path:
    file_path = Path(path or CALIBRATION_PATH)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return file_path
