"""Manifests, identity-aware splits, and dataset quality checks.

Ordinary edits are not labeled as deepfakes. Synthetic full-image collections
stay out of the facial-manipulation task unless the caller opts in. Groups are
split by source video or identity so neighboring frames cannot land in both
train and test.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

ORDINARY_EDITS = {
    "beauty_filter",
    "color_grade",
    "crop",
    "resize",
    "compression",
    "ordinary_edit",
    "screenshot",
}
FACE_MANIPULATIONS = {
    "face_swap",
    "reenactment",
    "lip_sync",
    "gan_face",
    "diffusion_face",
    "faceshifter",
    "partial_manipulation",
    "deepfake",
    "face2face",
    "faceswap",
    "neuraltextures",
    "deepfakes",
}
SYNTHETIC_FULL_IMAGE = {
    "synthetic_image",
    "full_image_synthesis",
    "genimage",
    "cifake",
}

# Access is gated by the publishers. This table is documentation, not a downloader.
DATASET_ACCESS = {
    "faceforensics++": {
        "auto_download": False,
        "access": "Request the download script from the FaceForensics form. A separate terms-of-use agreement is required.",
        "url": "https://github.com/ondyari/FaceForensics",
    },
    "celeb-df-v2": {
        "auto_download": False,
        "access": "Request access from the Celeb-DF authors. Original videos are third-party YouTube material under their terms of use.",
        "url": "https://github.com/yuezunli/celeb-deepfakeforensics",
    },
    "dfdc": {
        "auto_download": False,
        "access": "The Deepfake Detection Challenge dataset is released under Meta's dataset terms. Confirm the current license before use.",
        "url": "https://ai.meta.com/datasets/dfdc/",
    },
    "deeperforensics-1.0": {
        "auto_download": False,
        "access": "Request access from the DeeperForensics authors and follow their research license.",
        "url": "https://github.com/EndlessSora/DeeperForensics-1.0",
    },
    "wilddeepfake": {
        "auto_download": False,
        "access": "Follow the WildDeepfake authors' download and license terms. Do not assume redistribution is allowed.",
        "url": "https://github.com/deepfakeinthewild/deepfake-in-the-wild",
    },
    "genimage": {
        "auto_download": False,
        "access": "Full-image synthetic detection data. Keep it out of the facial deepfake split unless training that separate task.",
        "url": "https://github.com/GenImage-Dataset/GenImage",
    },
    "cifake": {
        "auto_download": False,
        "access": "CIFAR-scale real versus synthetic images. This is not a facial deepfake dataset. Confirm the Kaggle license before download.",
        "url": "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images",
    },
}


class LeakageError(RuntimeError):
    pass


@dataclass
class Sample:
    filepath: str
    label: str
    identity_id: str
    source_video_id: str
    dataset_name: str
    manipulation_type: str
    split: str
    quality_information: str
    group_id: str = ""
    label_source: str = ""

    def manifest_row(self) -> dict:
        return {
            "filepath": self.filepath,
            "label": self.label,
            "identity_id": self.identity_id,
            "source_video_id": self.source_video_id,
            "dataset_name": self.dataset_name,
            "manipulation_type": self.manipulation_type,
            "split": self.split,
            "quality_information": self.quality_information,
        }


def resolve_label(
    directory_label: str | None,
    manipulation_type: str | None,
    include_synthetic: bool = False,
) -> tuple[str | None, str]:
    kind = (manipulation_type or "").strip().lower().replace(" ", "_")
    folder = (directory_label or "").strip().upper()
    if kind in ORDINARY_EDITS:
        return "REAL", "ordinary_edit_not_deepfake"
    if kind in SYNTHETIC_FULL_IMAGE and not include_synthetic:
        return None, "synthetic_held_out_of_face_task"
    if kind in FACE_MANIPULATIONS:
        return "FAKE", "manipulation_type"
    if folder in {"REAL", "FAKE"}:
        return folder, "directory"
    return None, "unknown_label"


def make_group_id(dataset_name: str, source_video_id: str, identity_id: str, filepath: str) -> str:
    anchor = source_video_id or identity_id or filepath
    return f"{dataset_name}::{anchor}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path: Path, hash_size: int = 8) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    small = cv2.resize(image, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    return (small > small.mean()).astype(np.uint8).reshape(-1)


def deduplicate(samples: list[Sample], near_distance: int = 4) -> tuple[list[Sample], dict]:
    exact: dict[str, Sample] = {}
    kept: list[Sample] = []
    dropped_exact = 0
    conflicts = 0
    hashes: list[tuple[Sample, np.ndarray]] = []
    dropped_near = 0
    for sample in sorted(samples, key=lambda item: item.filepath):
        path = Path(sample.filepath)
        if not path.exists() or not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            kept.append(sample)
            continue
        digest = sha256_file(path)
        previous = exact.get(digest)
        if previous is not None:
            if previous.label != sample.label:
                conflicts += 1
                kept = [item for item in kept if item.filepath != previous.filepath]
                exact.pop(digest, None)
            dropped_exact += 1
            continue
        exact[digest] = sample
        image_hash = average_hash(path)
        if image_hash is None:
            kept.append(sample)
            continue
        duplicate = False
        for other, other_hash in hashes:
            if int(np.count_nonzero(image_hash != other_hash)) <= near_distance:
                if other.label != sample.label:
                    conflicts += 1
                    kept = [item for item in kept if item.filepath != other.filepath]
                    hashes = [
                        (item, digest)
                        for item, digest in hashes
                        if item.filepath != other.filepath
                    ]
                dropped_near += 1
                duplicate = True
                break
        if duplicate:
            continue
        hashes.append((sample, image_hash))
        kept.append(sample)
    return kept, {
        "dropped_exact": dropped_exact,
        "dropped_near": dropped_near,
        "label_conflicts": conflicts,
    }


def assign_splits(
    samples: list[Sample],
    ratios: tuple[float, ...] = (0.70, 0.15, 0.15),
    seed: int = 42,
    external_datasets: set[str] | None = None,
) -> list[Sample]:
    if len(ratios) == 3:
        names = ("train", "validation", "test")
    elif len(ratios) == 4:
        names = ("train", "validation", "calibration", "test")
    else:
        raise ValueError("Split ratios must contain 3 or 4 numbers.")
    external_datasets = {name.lower() for name in (external_datasets or set())}
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        sample.group_id = make_group_id(
            sample.dataset_name,
            sample.source_video_id,
            sample.identity_id,
            sample.filepath,
        )
        if sample.dataset_name.lower() in external_datasets or sample.split == "external":
            sample.split = "external"
            continue
        grouped[sample.group_id].append(sample)

    group_ids = sorted(grouped)
    rng = np.random.RandomState(seed)
    rng.shuffle(group_ids)
    sizes = []
    for group_id in group_ids:
        sizes.append((group_id, len(grouped[group_id])))
    sizes.sort(key=lambda item: item[1], reverse=True)
    total = sum(size for _, size in sizes) or 1
    targets = {name: ratio * total for name, ratio in zip(names, ratios)}
    counts = {name: 0 for name in names}
    assignment: dict[str, str] = {}
    for group_id, size in sizes:
        split = min(targets, key=lambda name: counts[name] / max(targets[name], 1e-6))
        assignment[group_id] = split
        counts[split] += size
    for sample in samples:
        if sample.split == "external":
            continue
        sample.split = assignment[sample.group_id]
    assert_no_leakage(samples)
    return samples


def assert_no_leakage(samples: list[Sample]) -> None:
    seen: dict[str, str] = {}
    for sample in samples:
        group = sample.group_id or make_group_id(
            sample.dataset_name,
            sample.source_video_id,
            sample.identity_id,
            sample.filepath,
        )
        previous = seen.get(group)
        if previous is not None and previous != sample.split:
            raise LeakageError(
                f"Group {group} appears in both {previous} and {sample.split}."
            )
        seen[group] = sample.split


def quality_report(samples: list[Sample], dedup_stats: dict | None = None) -> dict:
    by_split: dict[str, dict[str, int]] = defaultdict(lambda: {"REAL": 0, "FAKE": 0})
    by_dataset: dict[str, dict[str, int]] = defaultdict(lambda: {"REAL": 0, "FAKE": 0})
    by_manipulation: dict[str, int] = defaultdict(int)
    mixed_groups = 0
    groups: dict[str, set[str]] = defaultdict(set)
    unlinked_fakes = 0
    for sample in samples:
        by_split[sample.split][sample.label] += 1
        by_dataset[sample.dataset_name][sample.label] += 1
        by_manipulation[sample.manipulation_type or "unspecified"] += 1
        groups[sample.group_id].add(sample.label)
        if sample.label == "FAKE" and not sample.source_video_id and not sample.identity_id:
            unlinked_fakes += 1
    mixed_groups = sum(1 for labels in groups.values() if labels == {"REAL", "FAKE"})
    real = sum(item["REAL"] for item in by_split.values())
    fake = sum(item["FAKE"] for item in by_split.values())
    return {
        "samples": len(samples),
        "real": real,
        "fake": fake,
        "class_balance_fake_fraction": None if not samples else fake / len(samples),
        "by_split": {key: dict(value) for key, value in by_split.items()},
        "by_dataset": {key: dict(value) for key, value in by_dataset.items()},
        "by_manipulation": dict(by_manipulation),
        "groups": len(groups),
        "groups_with_real_and_fake": mixed_groups,
        "unlinked_fake_samples": unlinked_fakes,
        "dedup": dedup_stats or {},
        "leakage_check": "passed",
        "warning": (
            "Unlinked fake samples are isolated groups. Add source_video_id so a "
            "real video and its manipulations stay in one split."
            if unlinked_fakes
            else ""
        ),
    }


def write_manifest(samples: list[Sample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filepath",
        "label",
        "identity_id",
        "source_video_id",
        "dataset_name",
        "manipulation_type",
        "split",
        "quality_information",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.manifest_row())


def read_manifest(path: Path) -> list[Sample]:
    samples = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sample = Sample(
                filepath=row["filepath"],
                label=row["label"],
                identity_id=row.get("identity_id", ""),
                source_video_id=row.get("source_video_id", ""),
                dataset_name=row.get("dataset_name", ""),
                manipulation_type=row.get("manipulation_type", ""),
                split=row.get("split", ""),
                quality_information=row.get("quality_information", ""),
            )
            sample.group_id = make_group_id(
                sample.dataset_name,
                sample.source_video_id,
                sample.identity_id,
                sample.filepath,
            )
            samples.append(sample)
    return samples


def image_quality_blob(path: Path) -> str:
    image = cv2.imread(str(path))
    if image is None:
        return json.dumps({"readable": False})
    height, width = image.shape[:2]
    return json.dumps({"readable": True, "width": width, "height": height})


def _label_from_path(path: Path, root: Path) -> str | None:
    for parent in [path.parent, *path.parents]:
        if parent == root:
            break
        name = parent.name.lower()
        if name in {"real", "fake"}:
            return name.upper()
    return None


def _ffpp_fields(path: Path) -> tuple[str, str, str]:
    """Return dataset, manipulation, source id for a FaceForensics++ style path."""

    parts = [part.lower() for part in path.parts]
    manipulation = "original"
    if "manipulated_sequences" in parts:
        index = parts.index("manipulated_sequences")
        if index + 1 < len(parts):
            manipulation = path.parts[index + 1]
    stem = path.stem
    source = stem.split("_")[0]
    return "faceforensics++", manipulation, source


def scan_input(
    root: Path,
    layout: str = "generic",
    include_synthetic: bool = False,
    metadata_csv: Path | None = None,
) -> tuple[list[Sample], list[dict]]:
    root = Path(root)
    excluded: list[dict] = []
    samples: list[Sample] = []
    metadata: dict[str, dict] = {}
    if metadata_csv and metadata_csv.exists():
        with metadata_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                metadata[str(Path(row["filepath"]))] = row

    files = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    ]
    for path in sorted(files):
        extra = metadata.get(str(path), {})
        if layout == "ff++":
            dataset_name, manipulation, source = _ffpp_fields(path)
            directory_label = "REAL" if manipulation == "original" else "FAKE"
        else:
            relative = path.relative_to(root).parts
            folder_name = relative[0] if relative else root.name
            if folder_name.lower() in {"real", "fake"}:
                folder_name = root.name
            dataset_name = extra.get("dataset_name") or folder_name
            manipulation = extra.get("manipulation_type", "")
            source = extra.get("source_video_id", "")
            directory_label = extra.get("label") or _label_from_path(path, root)
        label, reason = resolve_label(directory_label, manipulation, include_synthetic)
        if label is None:
            excluded.append({"filepath": str(path), "reason": reason})
            continue
        identity = extra.get("identity_id", "")
        if layout == "ff++" and not source:
            source = path.stem.split("_")[0]
        sample = Sample(
            filepath=str(path),
            label=label,
            identity_id=identity,
            source_video_id=source if layout == "ff++" or extra.get("source_video_id") else source,
            dataset_name=dataset_name,
            manipulation_type=manipulation,
            split="",
            quality_information=image_quality_blob(path) if path.suffix.lower() in IMAGE_EXTENSIONS else json.dumps({"media": "video"}),
            label_source=reason,
        )
        if layout == "ff++":
            sample.source_video_id = source
        samples.append(sample)
    return samples, excluded


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    sample_fps: float = 1.0,
    max_frames: int = 16,
) -> list[Path]:
    """Save a duration-aware sample of frames. Frames keep one source id."""

    from src.video_detector import sample_frame_indices

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return []
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    indices = sample_frame_indices(frame_count, fps, sample_fps, max_frames)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    stem = video_path.stem
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        destination = out_dir / f"{stem}_f{int(index):06d}.png"
        if cv2.imwrite(str(destination), frame):
            written.append(destination)
    capture.release()
    return written


def expand_videos(samples: list[Sample], frame_root: Path, sample_fps: float = 1.0, max_frames: int = 16) -> tuple[list[Sample], list[dict]]:
    expanded: list[Sample] = []
    skipped: list[dict] = []
    for sample in samples:
        path = Path(sample.filepath)
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            expanded.append(sample)
            continue
        source = sample.source_video_id or str(path)
        frames = extract_video_frames(path, frame_root / sample.dataset_name, sample_fps, max_frames)
        if not frames:
            skipped.append({"filepath": sample.filepath, "reason": "unreadable_video"})
            continue
        for frame in frames:
            expanded.append(
                Sample(
                    filepath=str(frame),
                    label=sample.label,
                    identity_id=sample.identity_id,
                    source_video_id=source,
                    dataset_name=sample.dataset_name,
                    manipulation_type=sample.manipulation_type,
                    split="",
                    quality_information=image_quality_blob(frame),
                    label_source=sample.label_source,
                )
            )
    return expanded, skipped


def prepare(
    root: Path,
    manifest_path: Path,
    report_path: Path,
    layout: str = "generic",
    seed: int = 42,
    external_datasets: set[str] | None = None,
    include_synthetic: bool = False,
    metadata_csv: Path | None = None,
) -> dict:
    samples, excluded = scan_input(root, layout, include_synthetic, metadata_csv)
    samples, skipped_videos = expand_videos(samples, manifest_path.parent / "frames")
    excluded.extend(skipped_videos)
    samples, dedup_stats = deduplicate(samples)
    if not samples:
        report = {
            "samples": 0,
            "excluded": excluded,
            "dataset_access": DATASET_ACCESS,
            "blocked": "No readable labeled images or videos were found.",
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    assign_splits(samples, seed=seed, external_datasets=external_datasets)
    write_manifest(samples, manifest_path)
    report = quality_report(samples, dedup_stats)
    report["excluded"] = excluded
    report["manifest"] = str(manifest_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
