"""Class decisions from a fake-class score.

Equal thresholds reproduce the training rule: score >= 0.5 is FAKE. A gap
between the real and fake thresholds abstains. Abstaining is only appropriate
when those thresholds were selected on validation data. The defaults are equal,
so the default path does not abstain on difficult scores.
"""

from __future__ import annotations

import numpy as np

RESULTS = (
    "REAL",
    "DEEPFAKE",
    "INCONCLUSIVE",
    "NO_FACE",
    "INSUFFICIENT_EVIDENCE",
    "INVALID_MEDIA",
)


def decide_score(score: float, real_threshold: float, fake_threshold: float) -> str:
    if score is None or not np.isfinite(score):
        return "INCONCLUSIVE"
    if real_threshold > fake_threshold:
        raise ValueError("real_threshold cannot be greater than fake_threshold.")
    if real_threshold == fake_threshold:
        return "DEEPFAKE" if score >= fake_threshold else "REAL"
    if score >= fake_threshold:
        return "DEEPFAKE"
    if score <= real_threshold:
        return "REAL"
    return "INCONCLUSIVE"


def decide_media(
    score: float | None,
    real_threshold: float,
    fake_threshold: float,
    *,
    media_valid: bool,
    face_count: int,
    usable_face_count: int,
) -> str:
    if not media_valid:
        return "INVALID_MEDIA"
    if face_count <= 0:
        return "NO_FACE"
    if usable_face_count <= 0:
        return "INSUFFICIENT_EVIDENCE"
    return decide_score(score if score is not None else np.nan, real_threshold, fake_threshold)
