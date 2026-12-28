import csv
import json

import cv2
import numpy as np
import pytest

from src.augmentation import augment_rgb
from src.dataset import (
    LeakageError,
    Sample,
    assert_no_leakage,
    assign_splits,
    prepare,
    resolve_label,
)
from src.public_datasets import thinothw_label


def _sample(path, label, source, dataset="demo"):
    return Sample(
        filepath=str(path),
        label=label,
        identity_id="",
        source_video_id=source,
        dataset_name=dataset,
        manipulation_type="original" if label == "REAL" else "face_swap",
        split="",
        quality_information="{}",
    )


def test_beauty_filters_are_not_labeled_fake():
    label, reason = resolve_label("FAKE", "beauty_filter")
    assert label == "REAL"
    assert reason == "ordinary_edit_not_deepfake"


def test_full_image_synthesis_stays_out_of_the_face_task():
    label, reason = resolve_label("FAKE", "cifake")
    assert label is None
    assert "synthetic" in reason


def test_identity_groups_cannot_cross_splits(tmp_path):
    samples = []
    for index in range(12):
        path = tmp_path / f"{index}.png"
        image = np.full((16, 16, 3), index * 10, dtype=np.uint8)
        cv2.imwrite(str(path), image)
        source = f"video-{index // 2}"
        label = "REAL" if index % 2 == 0 else "FAKE"
        samples.append(_sample(path, label, source))
    assign_splits(samples, seed=3)
    assert_no_leakage(samples)
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample.group_id, set()).add(sample.split)
    assert all(len(splits) == 1 for splits in grouped.values())
    splits = {sample.split for sample in samples}
    assert "train" in splits
    assert "test" in splits


def test_leakage_is_rejected():
    first = _sample("a.png", "REAL", "same")
    second = _sample("b.png", "FAKE", "same")
    first.split = "train"
    second.split = "test"
    first.group_id = "demo::same"
    second.group_id = "demo::same"
    try:
        assert_no_leakage([first, second])
    except LeakageError:
        return
    raise AssertionError("expected a leakage error")


def test_thinothw_labels_are_not_copied_as_our_indices():
    assert thinothw_label(0) == "FAKE"
    assert thinothw_label(1) == "REAL"
    try:
        thinothw_label(2)
    except ValueError:
        return
    raise AssertionError("unknown publisher label was accepted")


def test_four_way_split_keeps_a_source_in_one_partition(tmp_path):
    samples = []
    for index in range(20):
        path = tmp_path / f"{index}.png"
        cv2.imwrite(str(path), np.full((8, 8, 3), index * 10, np.uint8))
        label = "REAL" if index % 2 == 0 else "FAKE"
        samples.append(_sample(path, label, f"source-{index // 2}"))
    assign_splits(samples, ratios=(0.70, 0.10, 0.10, 0.10), seed=1)
    assert_no_leakage(samples)
    splits = {sample.split for sample in samples}
    assert "train" in splits
    assert "calibration" in splits
    assert "test" in splits


def test_prepare_writes_a_manifest_and_report(tmp_path):
    root = tmp_path / "raw" / "phones"
    for label, color in (("REAL", 20), ("FAKE", 220)):
        folder = root / label
        folder.mkdir(parents=True)
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[:, :16, :] = color
        image[:8, :, 1] = 255 - color
        cv2.putText(image, label[:1], (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (int(color), 10, 200), 1)
        cv2.imwrite(str(folder / "frame.png"), image)
    manifest = tmp_path / "manifest.csv"
    report_path = tmp_path / "report.json"
    report = prepare(root, manifest, report_path, seed=1)
    assert report["samples"] == 2
    assert report["leakage_check"] == "passed"
    assert manifest.exists()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["real"] == 1
    assert saved["fake"] == 1


def test_prepare_expands_video_frames_under_one_source(tmp_path):
    folder = tmp_path / "raw" / "clips" / "FAKE"
    folder.mkdir(parents=True)
    video = folder / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (48, 32))
    if not writer.isOpened():
        pytest.skip("OpenCV could not open a video writer")
    for index in range(8):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        # Large, different spatial blocks so average-hash dedup keeps them.
        if index % 2 == 0:
            frame[:, : 6 * (index + 1), 0] = 255
        else:
            frame[: 4 * (index + 1), :, 1] = 255
        frame[index * 3 : index * 3 + 2, :, 2] = 255
        writer.write(frame)
    writer.release()
    manifest = tmp_path / "manifest.csv"
    report = prepare(tmp_path / "raw" / "clips", manifest, tmp_path / "report.json", seed=1)
    assert report["samples"] >= 2
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 2
    assert all(row["filepath"].lower().endswith(".png") for row in rows)
    assert len({row["source_video_id"] for row in rows}) == 1
    assert all(row["label"] == "FAKE" for row in rows)


def test_augmentation_keeps_shape_and_range_for_both_classes():
    image = np.full((48, 40, 3), 128, dtype=np.uint8)
    augmented = augment_rgb(image, np.random.default_rng(4))
    assert augmented.shape == image.shape
    assert augmented.dtype == np.uint8
    assert int(augmented.min()) >= 0
    assert int(augmented.max()) <= 255
