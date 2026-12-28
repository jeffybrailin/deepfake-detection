"""Evaluation metrics. Callers must pass an independent test split."""

from __future__ import annotations

import numpy as np

from src.calibration import brier_score, expected_calibration_error


def _safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    finite = np.isfinite(probabilities)
    labels = labels[finite]
    probabilities = probabilities[finite]
    if len(labels) == 0:
        return {"samples": 0, "error": "no_finite_scores"}
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    metrics = {
        "samples": int(len(labels)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "sensitivity": _safe_div(true_positive, true_positive + false_negative),
        "specificity": _safe_div(true_negative, true_negative + false_positive),
        "false_positive_rate": _safe_div(false_positive, false_positive + true_negative),
        "false_negative_rate": _safe_div(false_negative, false_negative + true_positive),
        "confusion_matrix": {
            "true_negative": int(true_negative),
            "false_positive": int(false_positive),
            "false_negative": int(false_negative),
            "true_positive": int(true_positive),
        },
        "brier_score": brier_score(probabilities, labels),
        "expected_calibration_error": expected_calibration_error(probabilities, labels),
    }
    if len(np.unique(labels)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities))
        metrics["pr_auc"] = float(average_precision_score(labels, probabilities))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def coverage_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    decisions: list[str],
    threshold: float = 0.5,
) -> dict:
    labels = np.asarray(labels).astype(int)
    decisions = np.asarray(decisions)
    abstained = np.isin(
        decisions,
        ["INCONCLUSIVE", "NO_FACE", "INSUFFICIENT_EVIDENCE", "INVALID_MEDIA"],
    )
    decided = ~abstained
    report = {
        "samples": int(len(labels)),
        "abstentions": int(abstained.sum()),
        "abstention_rate": float(abstained.mean()) if len(labels) else None,
        "coverage": float(decided.mean()) if len(labels) else None,
    }
    if decided.sum() == 0:
        report["accuracy_on_decided"] = None
        return report
    report["on_decided"] = classification_metrics(
        labels[decided],
        np.asarray(probabilities)[decided],
        threshold,
    )
    return report


def grouped_bootstrap_auc(
    labels: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    iterations: int = 200,
    seed: int = 0,
) -> dict | None:
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 2 or len(np.unique(labels)) < 2:
        return None
    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(iterations):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        mask = np.isin(groups, chosen)
        # A resampled group that is drawn twice should count twice.
        parts_y = []
        parts_p = []
        for group in chosen:
            group_mask = groups == group
            parts_y.append(labels[group_mask])
            parts_p.append(probabilities[group_mask])
        y = np.concatenate(parts_y)
        p = np.concatenate(parts_p)
        if len(np.unique(y)) < 2:
            continue
        scores.append(float(roc_auc_score(y, p)))
    if not scores:
        return None
    array = np.array(scores)
    return {
        "iterations": int(len(array)),
        "auc_mean": float(array.mean()),
        "auc_lower": float(np.percentile(array, 2.5)),
        "auc_upper": float(np.percentile(array, 97.5)),
    }


def select_threshold(probabilities: np.ndarray, labels: np.ndarray, max_fpr: float = 0.05) -> dict:
    """Pick an operating point on validation data. Do not pass the test split."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    candidates = np.unique(np.concatenate([probabilities, [0.5]]))
    best_constrained = None
    best_youden = None
    for threshold in candidates:
        predictions = probabilities >= threshold
        positives = max(1, int((labels == 1).sum()))
        negatives = max(1, int((labels == 0).sum()))
        true_positive = int(((predictions == 1) & (labels == 1)).sum())
        false_positive = int(((predictions == 1) & (labels == 0)).sum())
        tpr = true_positive / positives
        fpr = false_positive / negatives
        youden = tpr - fpr
        row = {
            "threshold": float(threshold),
            "true_positive_rate": float(tpr),
            "false_positive_rate": float(fpr),
            "youden": float(youden),
        }
        if best_youden is None or youden > best_youden["youden"]:
            best_youden = row
        if fpr <= max_fpr and (
            best_constrained is None or tpr > best_constrained["true_positive_rate"]
        ):
            best_constrained = row
    if best_constrained is not None:
        best_constrained["criterion"] = f"max_tpr_at_fpr_le_{max_fpr}"
        return best_constrained
    best_youden["criterion"] = "max_youden_no_threshold_met_fpr_target"
    return best_youden


def _accepted_errors(probabilities: np.ndarray, labels: np.ndarray, real_threshold: float, fake_threshold: float) -> dict:
    real_mask = probabilities <= real_threshold if real_threshold < fake_threshold else probabilities < fake_threshold
    fake_mask = probabilities >= fake_threshold
    if real_threshold == fake_threshold:
        real_mask = probabilities < fake_threshold
        fake_mask = probabilities >= fake_threshold
    abstained = ~(real_mask | fake_mask)
    accepted_real = int(real_mask.sum())
    accepted_fake = int(fake_mask.sum())
    return {
        "accepted_real": accepted_real,
        "accepted_fake": accepted_fake,
        "accepted_real_error": float(labels[real_mask].mean()) if accepted_real else None,
        "accepted_fake_error": float((labels[fake_mask] == 0).mean()) if accepted_fake else None,
        "abstention_rate": float(abstained.mean()) if len(labels) else None,
        "coverage": float((~abstained).mean()) if len(labels) else None,
    }


def select_decision_band(
    probabilities: np.ndarray,
    labels: np.ndarray,
    max_error: float = 0.05,
    max_abstention: float = 0.40,
) -> dict:
    """Choose REAL and DEEPFAKE thresholds on a calibration split.

    A single threshold is kept when it already meets both global error caps.
    A gap is used only when both accepted decisions stay within max_error and
    abstention stays within max_abstention. Otherwise the single operating
    point is returned and the missing band is recorded.
    """

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    single = select_threshold(probabilities, labels, max_fpr=max_error)
    threshold = float(single["threshold"])
    predictions = probabilities >= threshold
    negatives = max(1, int((labels == 0).sum()))
    positives = max(1, int((labels == 1).sum()))
    global_fpr = int(((predictions == 1) & (labels == 0)).sum()) / negatives
    global_fnr = int(((predictions == 0) & (labels == 1)).sum()) / positives
    point = _accepted_errors(probabilities, labels, threshold, threshold)
    base = {
        "real_threshold": threshold,
        "fake_threshold": threshold,
        "band": False,
        "global_false_positive_rate": float(global_fpr),
        "global_false_negative_rate": float(global_fnr),
        "single_threshold": single,
        **point,
    }
    if global_fpr <= max_error and global_fnr <= max_error:
        base["criterion"] = "single_threshold_meets_global_error_caps"
        return base

    candidates = np.unique(probabilities)
    best = None
    for real_threshold in candidates:
        for fake_threshold in candidates:
            if fake_threshold <= real_threshold:
                continue
            stats = _accepted_errors(probabilities, labels, float(real_threshold), float(fake_threshold))
            if stats["accepted_real"] == 0 or stats["accepted_fake"] == 0:
                continue
            if stats["abstention_rate"] > max_abstention:
                continue
            if stats["accepted_real_error"] > max_error or stats["accepted_fake_error"] > max_error:
                continue
            rank = (
                stats["abstention_rate"],
                stats["accepted_real_error"] + stats["accepted_fake_error"],
                float(fake_threshold) - float(real_threshold),
            )
            if best is None or rank < best[0]:
                best = (rank, float(real_threshold), float(fake_threshold), stats)
    if best is None:
        base["criterion"] = "low_error_band_unavailable"
        return base
    _, real_threshold, fake_threshold, stats = best
    return {
        "real_threshold": real_threshold,
        "fake_threshold": fake_threshold,
        "band": True,
        "criterion": "accepted_error_caps_with_abstention_limit",
        "global_false_positive_rate": float(global_fpr),
        "global_false_negative_rate": float(global_fnr),
        "single_threshold": single,
        **stats,
    }
