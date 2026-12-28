"""Export real training crops when shard 3 verifies, then train the pilot head.

This process resumes work after the agent session exits. It does not start
another download.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARD = ROOT / "dataset" / "downloads" / "thinothw" / "train-00003-of-00004.parquet"
PARTIAL = SHARD.with_suffix(SHARD.suffix + ".partial")
EXPECTED = 504052229
SHA256 = "5c5d92d6698aaf2ff7789e3052beed6be459484e6cb9097c0325ab17637c6ce5"
STATUS = ROOT / "reports" / "pilot_worker_result.json"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def _length(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            return handle.tell()
    except OSError:
        return path.stat().st_size


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wait() -> None:
    last = -1
    deadline = time.time() + 6 * 60 * 60
    while time.time() < deadline:
        if _length(SHARD) == EXPECTED:
            digest = _sha256(SHARD)
            if digest != SHA256:
                raise SystemExit(f"shard 3 checksum mismatch: {digest}")
            print("shard 3 verified", flush=True)
            return
        current = _length(PARTIAL)
        if current != last:
            print(f"shard 3 partial {current}/{EXPECTED}", flush=True)
            last = current
        time.sleep(20)
    raise SystemExit("shard 3 was not verified within 6 hours")


def _run(args: list[str]) -> None:
    completed = subprocess.run([str(PYTHON), *args], cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"command failed ({completed.returncode}): {' '.join(args)}")


def _merge() -> Path:
    import sys

    sys.path.insert(0, str(ROOT))
    from src.dataset import read_manifest

    base = read_manifest(ROOT / "dataset" / "manifest_pilot.csv")
    kept = [sample for sample in base if sample.split != "train"]
    train = read_manifest(ROOT / "dataset" / "manifest_pilot_train.csv")
    real = read_manifest(ROOT / "dataset" / "manifest_pilot_real.csv")
    seen = set()
    balanced = []
    for sample in train + real:
        if sample.split != "train":
            continue
        info = json.loads(sample.quality_information or "{}")
        publisher = info.get("publisher_label")
        if sample.label == "FAKE" and publisher != 0:
            raise SystemExit(f"label mapping failed for {sample.filepath}")
        if sample.label == "REAL" and publisher != 1:
            raise SystemExit(f"label mapping failed for {sample.filepath}")
        if sample.label not in Path(sample.filepath).parts:
            raise SystemExit(f"folder label mismatch for {sample.filepath}")
        digest = hashlib.sha256(Path(sample.filepath).read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        balanced.append(sample)
    counts = {label: sum(sample.label == label for sample in balanced) for label in ("REAL", "FAKE")}
    if counts["REAL"] < 800 or counts["FAKE"] < 800:
        raise SystemExit(f"balanced train is short: {counts}")
    destination = ROOT / "dataset" / "manifest_pilot_balanced.csv"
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
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample in kept + balanced:
            writer.writerow(sample.manifest_row())
    print(json.dumps({"train": counts, "manifest": str(destination), "examples": [sample.filepath for sample in balanced[:4]]}), flush=True)
    return destination


def _class_count(path: Path, label: str) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for row in csv.DictReader(handle) if row.get("label") == label and row.get("split") == "train")


def main():
    _wait()
    if _class_count(ROOT / "dataset" / "manifest_pilot_real.csv", "REAL") < 800:
        _run(
            [
                "scripts/validate_datasets.py",
                "--export",
                "--max-per-class",
                "800",
                "--splits",
                "train",
                "--name-contains",
                "train-00003",
                "--output-dir",
                "dataset/extracted/thinothw-pilot",
                "--manifest",
                "dataset/manifest_pilot_real.csv",
                "--report",
                "reports/dataset_quality_real.json",
            ]
        )
    # The first 800 fake files include 3 exact duplicates, which leaves 797 unique fakes.
    _run(
        [
            "scripts/validate_datasets.py",
            "--export",
            "--max-per-class",
            "900",
            "--splits",
            "train",
            "--name-contains",
            "train-00000",
            "--output-dir",
            "dataset/extracted/thinothw-pilot",
            "--manifest",
            "dataset/manifest_pilot_train.csv",
            "--report",
            "reports/dataset_quality_train.json",
        ]
    )
    manifest = _merge()
    _run(["scripts/train_efficientnet_pilot.py", str(manifest)])
    STATUS.write_text(
        json.dumps({"status": "pilot_training_finished", "manifest": str(manifest)}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
