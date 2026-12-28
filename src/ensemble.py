"""Probability averaging helpers.

These functions are not used by the Flask app. An ensemble is not deployed:
only one trained model exists, and no labeled comparison has shown a gain.
"""

from __future__ import annotations

import numpy as np


def mean_probabilities(probabilities: np.ndarray) -> np.ndarray:
    array = np.asarray(probabilities, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("Expected a (n_models, n_samples) array.")
    return array.mean(axis=0)


def weighted_mean(probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    array = np.asarray(probabilities, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or len(weights) != array.shape[0]:
        raise ValueError("weights must have one value per model.")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative.")
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("weights must sum to a positive finite number.")
    return (array * (weights / total)[:, None]).sum(axis=0)
