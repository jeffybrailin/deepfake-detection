"""Export and check the ThinothW parquet release.

Publisher labels are 0 = fake and 1 = real. This script stores REAL and FAKE
names. It does not copy the publisher integer into our model index.

The parquet files have no identity column. Train and test stay on the
publisher split. One third of the publisher validation images, chosen by a
hash of the filename, become the calibration split. That is about 70/10/5/15,
not a fresh 70/10/10/10 reshuffle, because reshuffling would destroy the
publisher's identity isolation.

PowerShell:
    .\\.venv\\Scripts\\python.exe scripts\\validate_datasets.py --export
    .\\.venv\\Scripts\\python.exe scripts\\validate_datasets.py --export --max-per-class 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import Sample, quality_report, write_manifest
from src.public_datasets import thinothw_label

DOWNLOADS = ROOT / "dataset" / "downloads" / "thinothw"
EXTRACTED = ROOT / "dataset" / "extracted" / "thinothw"


def _batches(path: Path):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    yield from parquet.iter_batches(batch_size=64, columns=["image", "label"])


def _image_bytes(value) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, dict):
        blob = value.get("bytes")
        return bytes(blob) if blob else None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return None


def _calibration_split(official: str, filename: str) -> str:
    if official != "validation":
        return official
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()
    if int(digest[:8], 16) % 3 == 0:
        return "calibration"
    return "validation"


def export_parquet(source: Path, official_split: str, output_root: Path, max_per_class: int) -> dict:
    import cv2

    counts: Counter[str] = Counter()
    written = []
    rejected = []
    widths = []
    heights = []
    index = 0
    for batch in _batches(source):
        rows = batch.to_pydict()
        for image_value, raw_label in zip(rows["image"], rows["label"]):
            index += 1
            try:
                label = thinothw_label(raw_label)
            except ValueError as error:
                rejected.append({"index": index, "reason": str(error)})
                continue
            if max_per_class and counts[label] >= max_per_class:
                if all(counts[name] >= max_per_class for name in ("REAL", "FAKE")):
                    return _summary(source, official_split, written, rejected, widths, heights, stopped=True)
                continue
            blob = _image_bytes(image_value)
            if not blob:
                rejected.append({"index": index, "reason": "missing_image_bytes"})
                continue
            decoded = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None or decoded.size == 0:
                rejected.append({"index": index, "reason": "unreadable_image"})
                continue
            filename = f"{official_split}_{index:07d}.jpg"
            split = _calibration_split(official_split, filename)
            destination = output_root / split / label / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), decoded, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                rejected.append({"index": index, "reason": "write_failed"})
                continue
            counts[label] += 1
            heights.append(int(decoded.shape[0]))
            widths.append(int(decoded.shape[1]))
            written.append(
                Sample(
                    filepath=str(destination),
                    label=label,
                    identity_id="",
                    source_video_id=f"publisher-{official_split}-row-{index}",
                    dataset_name="thinothw-identity-isolated",
                    manipulation_type="face_crop_method_not_in_parquet",
                    split=split,
                    quality_information=json.dumps(
                        {
                            "width": int(decoded.shape[1]),
                            "height": int(decoded.shape[0]),
                            "publisher_split": official_split,
                            "publisher_label": int(raw_label),
                            "publisher_label_meaning": "0=fake,1=real",
                        }
                    ),
                )
            )
    return _summary(source, official_split, written, rejected, widths, heights, stopped=False)


def _summary(source, official_split, written, rejected, widths, heights, stopped: bool) -> dict:
    return {
        "source": str(source),
        "publisher_split": official_split,
        "samples": written,
        "rejected": rejected,
        "stopped_at_cap": stopped,
        "width_min": int(min(widths)) if widths else None,
        "width_max": int(max(widths)) if widths else None,
        "height_min": int(min(heights)) if heights else None,
        "height_max": int(max(heights)) if heights else None,
    }


def _exact_duplicates(samples: list[Sample]) -> int:
    seen = {}
    duplicates = 0
    for sample in samples:
        path = Path(sample.filepath)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            duplicates += 1
        else:
            seen[digest] = sample.filepath
    return duplicates


def main():
    parser = argparse.ArgumentParser(description="Validate and export downloaded parquet datasets.")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--download-dir", type=Path, default=DOWNLOADS)
    parser.add_argument("--output-dir", type=Path, default=EXTRACTED)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dataset" / "manifest.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "dataset_quality.json")
    parser.add_argument("--max-per-class", type=int, default=0, help="Cap per publisher split and class. 0 exports all.")
    parser.add_argument(
        "--splits",
        default="train,validation,test",
        help="Comma-separated publisher splits to export. Partial files are ignored.",
    )
    parser.add_argument(
        "--name-contains",
        default="",
        help="Export only parquet files whose names contain this text.",
    )
    args = parser.parse_args()
    requested = {item.strip() for item in args.splits.split(",") if item.strip()}
    files = {
        "train": sorted(args.download_dir.glob("train-*.parquet")),
        "validation": sorted(args.download_dir.glob("validation-*.parquet")),
        "test": sorted(args.download_dir.glob("test-*.parquet")),
    }
    files = {
        name: [path for path in paths if args.name_contains in path.name]
        for name, paths in files.items()
        if name in requested
    }
    present = {name: [str(path) for path in paths] for name, paths in files.items()}
    if not any(files.values()):
        payload = {
            "status": "blocked",
            "reason": "no_parquet_files",
            "download_dir": str(args.download_dir),
            "samples": 0,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 2
    if not args.export:
        print(json.dumps({"present": present}, indent=2))
        return 0

    samples: list[Sample] = []
    file_reports = []
    for official, paths in files.items():
        for path in paths:
            print(f"EXPORT {path.name}", flush=True)
            summary = export_parquet(path, official, args.output_dir, args.max_per_class)
            summary["exported_rows"] = len(summary["samples"])
            samples.extend(summary.pop("samples"))
            summary["rejected_count"] = len(summary["rejected"])
            summary["rejected"] = summary["rejected"][:20]
            file_reports.append(summary)
            print(f"EXPORTED running_total {len(samples)}", flush=True)
            labels_present = sorted({sample.label for sample in samples})
            if labels_present != ["FAKE", "REAL"]:
                print(
                    f"WARNING {official} export has classes {labels_present}. "
                    "A capped single-class shard cannot train a binary model.",
                    flush=True,
                )
    for sample in samples:
        sample.group_id = f"thinothw::{Path(sample.filepath).name}"
    duplicates = _exact_duplicates(samples)
    report = quality_report(samples, {"dropped_exact": duplicates, "dropped_near": None})
    report["leakage_check"] = (
        "publisher_row_ids_do_not_cross_train_and_test; "
        "validation_and_calibration_are_not_identity_isolated"
    )
    report["near_duplicate_check"] = "not_run_pairwise_hash_does_not_scale"
    report["max_per_class"] = args.max_per_class
    report["publisher_split_preserved"] = True
    report["identity_column_present"] = False
    report["split_policy"] = (
        "Publisher train and test are unchanged. A deterministic one-third of "
        "publisher validation becomes calibration. Identities are not in the "
        "parquet, so validation and calibration may share an unknown identity. "
        "Train and test do not share publisher rows."
    )
    report["files"] = file_reports
    report["present_parquet"] = present
    report["exact_duplicate_files"] = duplicates
    write_manifest(samples, args.manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("samples", "real", "fake", "by_split", "exact_duplicate_files")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
