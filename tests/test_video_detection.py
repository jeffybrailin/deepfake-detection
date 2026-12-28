import cv2
import numpy as np
import pytest

from src.ensemble import mean_probabilities, weighted_mean
from src.video_detector import (
    aggregate_video_scores,
    sample_frame_indices,
    trimmed_mean,
)


def test_sampling_covers_the_whole_video_and_respects_the_cap():
    indices = sample_frame_indices(1000, fps=25, sample_fps=2, max_frames=32)
    assert indices[0] == 0
    assert indices[-1] == 999
    assert len(indices) <= 32
    assert len(indices) == len(set(indices))


def test_single_spike_does_not_decide_the_video():
    scores = [0.1] * 10 + [0.99]
    summary = aggregate_video_scores(
        scores,
        [1.0] * len(scores),
        list(range(len(scores))),
        real_threshold=0.5,
        fake_threshold=0.5,
        segment_threshold=0.65,
        min_segment_frames=3,
    )
    assert summary["median"] < 0.5
    assert summary["decision"] == "REAL"
    assert summary["suspicious_segments"] == []
    assert summary["policy_validated"] is False


def test_short_manipulated_segment_is_not_averaged_away():
    scores = [0.1] * 12 + [0.9, 0.92, 0.91] + [0.1] * 5
    summary = aggregate_video_scores(
        scores,
        [1.0] * len(scores),
        [index / 2 for index in range(len(scores))],
        real_threshold=0.5,
        fake_threshold=0.5,
        segment_threshold=0.65,
        min_segment_frames=3,
    )
    assert summary["median"] < 0.5
    assert summary["decision"] == "DEEPFAKE"
    assert summary["suspicious_segments"]
    assert summary["policy_validated"] is False


def test_empty_scores_are_inconclusive():
    summary = aggregate_video_scores([], [], [], real_threshold=0.5, fake_threshold=0.5, segment_threshold=0.65, min_segment_frames=3)
    assert summary["decision"] == "INCONCLUSIVE"


def test_trimmed_mean_drops_extremes_when_long_enough():
    values = np.array([0.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 1.0])
    assert trimmed_mean(values) == np.median([0.4] * 8)


def test_blank_video_returns_no_face(tmp_path):
    path = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 96))
    if not writer.isOpened():
        pytest.skip("OpenCV could not open an MJPG writer on this machine.")
    frame = np.full((96, 96, 3), 30, dtype=np.uint8)
    for _ in range(5):
        writer.write(frame)
    writer.release()
    from src.video_detector import predict_video_path

    result = predict_video_path(str(path))
    assert result["result"] == "NO_FACE"
    assert result["model_score"] is None


def test_probability_averaging_is_not_a_deployed_model():
    values = np.array([[0.2, 0.8], [0.4, 0.6]])
    assert np.allclose(mean_probabilities(values), [0.3, 0.7])
    assert np.allclose(weighted_mean(values, np.array([1.0, 3.0])), [0.35, 0.65])
