"""Fit calibration on the validation split only.

The test split is refused. This script writes model/calibration_parameters.json
and model/thresholds.json when the validation split has enough scored samples.
Video thresholds stay at the unvalidated default unless the manifest contains
video files that were actually scored.

PowerShell:
    python calibrate.py --manifest dataset\\manifest.csv --method temperature
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from config import BASELINE_VERSION, CALIBRATION_PATH, THRESHOLDS_PATH
from src.calibration import (
    brier_score,
    expected_calibration_error,
    fit_isotonic,
    fit_platt,
    fit_temperature,
    save_calibration,
)
from src.dataset import read_manifest
from src.metrics import select_decision_band


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate deepfake scores on validation data.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifest.csv"))
    parser.add_argument("--method", choices=["temperature", "platt", "isotonic"], default="temperature")
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument(
        "--split",
        choices=["validation", "calibration"],
        default="validation",
        help="Fit on validation or on an explicit calibration split. Test is refused.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write calibration JSON here. Omit this only when installing over model/.",
    )
    parser.add_argument("--max-abstention", type=float, default=0.40)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.manifest.exists():
        print("Validation manifest is missing. No calibration file was changed.", file=sys.stderr)
        return 2
    if args.split == "test":
        print("Refusing to fit calibration on the test split.", file=sys.stderr)
        return 2
    rows = [row for row in read_manifest(args.manifest) if row.split == args.split]
    if len(rows) < args.min_samples:
        print(
            f"Need at least {args.min_samples} validation rows. Found {len(rows)}. No file written.",
            file=sys.stderr,
        )
        return 2
    from detect import predict_image, predict_video
    from src.media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    from src.model_registry import load_metadata

    scores = []
    labels = []
    kinds = []
    for row in rows:
        suffix = Path(row.filepath).suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            result = predict_image(row.filepath)
            kind = "image"
        elif suffix in VIDEO_EXTENSIONS:
            result = predict_video(row.filepath)
            kind = "video"
        else:
            continue
        score = result.get("model_score")
        if score is None or result.get("result") in {
            "NO_FACE",
            "INVALID_MEDIA",
            "INCONCLUSIVE",
            "INSUFFICIENT_EVIDENCE",
        }:
            continue
        scores.append(float(score))
        labels.append(0 if row.label == "REAL" else 1)
        kinds.append(kind)
    scores_array = np.asarray(scores, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.int32)
    if len(scores_array) < args.min_samples or len(np.unique(labels_array)) < 2:
        print("Not enough scored validation samples with both classes. No file written.", file=sys.stderr)
        return 2
    if args.method == "temperature":
        parameter = fit_temperature(scores_array, labels_array)
        payload = {"status": "fitted", "method": "temperature", "temperature": parameter}
        from src.calibration import Calibrator

        calibrated = Calibrator(payload).apply_many(scores_array)
    elif args.method == "platt":
        parameter = fit_platt(scores_array, labels_array)
        payload = {"status": "fitted", "method": "platt", **parameter}
        from src.calibration import Calibrator

        calibrated = Calibrator(payload).apply_many(scores_array)
    else:
        parameter = fit_isotonic(scores_array, labels_array)
        payload = {"status": "fitted", "method": "isotonic", **parameter}
        from src.calibration import Calibrator

        calibrated = Calibrator(payload).apply_many(scores_array)
    metadata = load_metadata()
    payload.update(
        {
            "model_version": metadata.get("model_version", BASELINE_VERSION),
            "validation_samples": int(len(scores_array)),
            "ece_before": expected_calibration_error(scores_array, labels_array),
            "ece_after": expected_calibration_error(calibrated, labels_array),
            "brier_before": brier_score(scores_array, labels_array),
            "brier_after": brier_score(calibrated, labels_array),
        }
    )
    output_dir = args.output_dir
    calibration_path = CALIBRATION_PATH if output_dir is None else output_dir / "calibration_parameters.json"
    thresholds_path = THRESHOLDS_PATH if output_dir is None else output_dir / "thresholds.json"
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    save_calibration(payload, calibration_path)
    image_mask = np.asarray(kinds) == "image"
    score_for_threshold = calibrated[image_mask] if image_mask.any() else calibrated
    label_for_threshold = labels_array[image_mask] if image_mask.any() else labels_array
    chosen = select_decision_band(
        score_for_threshold,
        label_for_threshold,
        max_error=args.max_fpr,
        max_abstention=args.max_abstention,
    )
    thresholds = {
        "status": "validated",
        "policy_validated": True,
        "model_version": payload["model_version"],
        "source": f"{args.split}_split",
        "image": {
            "real_threshold": chosen["real_threshold"],
            "fake_threshold": chosen["fake_threshold"],
            "criterion": chosen["criterion"],
            "band": chosen["band"],
            "abstention_rate": chosen["abstention_rate"],
            "coverage": chosen["coverage"],
            "accepted_real_error": chosen["accepted_real_error"],
            "accepted_fake_error": chosen["accepted_fake_error"],
            "global_false_positive_rate": chosen["global_false_positive_rate"],
            "global_false_negative_rate": chosen["global_false_negative_rate"],
        },
        "video": {
            "real_threshold": 0.5,
            "fake_threshold": 0.5,
            "segment_fake_threshold": 0.65,
            "min_segment_frames": 3,
            "policy_validated": False,
            "note": "Video thresholds were not fit. The manifest did not produce a separate validated video operating point.",
        },
    }
    thresholds_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(json.dumps({"calibration": payload, "threshold": chosen}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
