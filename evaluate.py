"""Evaluate an independent test split, or run the synthetic baseline probe.

The test split is never used to pick thresholds. Pass --split test. Other
splits are refused unless --allow-nontest is set, and that result must not be
reported as held-out performance.

PowerShell:
    python evaluate.py --probe
    python evaluate.py --manifest dataset\\manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from config import REPORTS_DIR
from src.dataset import read_manifest
from src.metrics import classification_metrics, coverage_metrics, grouped_bootstrap_auc


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate deepfake detection.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifest.csv"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--allow-nontest", action="store_true")
    parser.add_argument("--probe", action="store_true", help="Run the synthetic baseline probe and exit.")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "evaluation_metrics.json")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for a smoke run. 0 means all rows.")
    parser.add_argument("--predictions", type=Path, default=None, help="Append-only score checkpoint.")
    parser.add_argument(
        "--score-unusable-faces",
        action="store_true",
        help="Score a detected face even when the usability gate rejects it. Used for already-cropped benchmark images.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--confusion", type=Path, default=None)
    return parser.parse_args()


def _plots(labels, probabilities, output_dir: Path, confusion_path: Path | None = None) -> list[str]:
    written = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, confusion_matrix
    except ImportError as error:
        return [f"plots_skipped:{error}"]
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    finite = np.isfinite(probabilities)
    labels = labels[finite]
    probabilities = probabilities[finite]
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return ["plots_skipped:need_both_classes"]
    matrix = confusion_matrix(labels, probabilities >= 0.5, labels=[0, 1])
    display = ConfusionMatrixDisplay(matrix, display_labels=["REAL", "FAKE"])
    display.plot()
    path = confusion_path or (output_dir / "confusion_matrix.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    written.append(str(path))
    RocCurveDisplay.from_predictions(labels, probabilities)
    path = output_dir / "roc_curve.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    written.append(str(path))
    PrecisionRecallDisplay.from_predictions(labels, probabilities)
    path = output_dir / "precision_recall_curve.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    written.append(str(path))
    return written


def _history_plots(output_dir: Path) -> list[str]:
    history = output_dir / "training_history.csv"
    if not history.exists():
        return []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import csv
    except ImportError:
        return []
    with history.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "accuracy" not in rows[0] or "loss" not in rows[0]:
        return []
    epochs = list(range(1, len(rows) + 1))
    written = []
    for metric, filename in (("accuracy", "accuracy_curve.png"), ("loss", "loss_curve.png")):
        plt.figure()
        plt.plot(epochs, [float(row[metric]) for row in rows], label=f"train_{metric}")
        val_key = f"val_{metric}"
        if val_key in rows[0]:
            plt.plot(epochs, [float(row[val_key]) for row in rows], label=val_key)
        plt.xlabel("epoch")
        plt.legend()
        path = output_dir / filename
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        written.append(str(path))
    return written


_PREDICTION_FIELDS = ("filepath", "label", "model_score", "decision")


def _finished_paths(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["filepath"] for row in csv.DictReader(handle) if row.get("filepath")}


def _drop_unscored(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    kept = [row for row in rows if (row.get("model_score") or "").strip()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PREDICTION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    return len(rows) - len(kept)


def _append_predictions(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PREDICTION_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def _score_distribution(labels: np.ndarray, scores: np.ndarray) -> dict:
    report = {}
    for name, class_index in (("real", 0), ("fake", 1)):
        chosen = scores[(labels == class_index) & np.isfinite(scores)]
        if len(chosen) == 0:
            report[name] = {"samples": 0}
            continue
        report[name] = {
            "samples": int(len(chosen)),
            "mean": float(np.mean(chosen)),
            "median": float(np.median(chosen)),
            "p10": float(np.percentile(chosen, 10)),
            "p90": float(np.percentile(chosen, 90)),
            "fraction_at_or_above_0_5": float(np.mean(chosen >= 0.5)),
        }
    return report


def _score_rows_in_batches(rows, predictions_path: Path, batch_size: int, score_unusable: bool = False) -> dict:
    from src.decisions import decide_score
    from src.face_detector import detect_faces
    from src.media import load_image_bgr
    from src.model_registry import get_runtime, predict_batch
    from src.preprocessing import bgr_to_rgb, prepare_model_input

    runtime = get_runtime()
    image_thresholds = runtime.thresholds.get("image") or {}
    real_threshold = float(image_thresholds.get("real_threshold", 0.5))
    fake_threshold = float(image_thresholds.get("fake_threshold", 0.5))
    finished = _finished_paths(predictions_path)
    pending_tensors = []
    pending_rows = []
    scored = len(finished)
    gate = {"already_scored": len(finished), "unusable_scored": 0, "unusable_skipped": 0, "no_face": 0, "invalid_media": 0}

    def flush() -> None:
        nonlocal scored
        if not pending_tensors:
            return
        scores = predict_batch(runtime, np.concatenate(pending_tensors, axis=0))
        payload = []
        for sample, score in zip(pending_rows, scores):
            value = float(score)
            payload.append(
                {
                    "filepath": sample.filepath,
                    "label": sample.label,
                    "model_score": f"{value:.8f}",
                    "decision": decide_score(value, real_threshold, fake_threshold),
                }
            )
        _append_predictions(predictions_path, payload)
        scored += len(payload)
        print(f"scored {scored}/{len(rows)}", flush=True)
        pending_tensors.clear()
        pending_rows.clear()

    for sample in rows:
        if sample.filepath in finished:
            continue
        image = load_image_bgr(sample.filepath)
        if image is None:
            gate["invalid_media"] += 1
            _append_predictions(
                predictions_path,
                [{"filepath": sample.filepath, "label": sample.label, "model_score": "", "decision": "INVALID_MEDIA"}],
            )
            scored += 1
            continue
        faces = detect_faces(image)
        usable = [face for face in faces if face.usable]
        if not usable and (not faces or not score_unusable):
            decision = "NO_FACE" if not faces else "INSUFFICIENT_EVIDENCE"
            gate["no_face" if not faces else "unusable_skipped"] += 1
            _append_predictions(
                predictions_path,
                [{"filepath": sample.filepath, "label": sample.label, "model_score": "", "decision": decision}],
            )
            scored += 1
            continue
        if not usable:
            gate["unusable_scored"] += 1
        pending_tensors.append(prepare_model_input(bgr_to_rgb(image), runtime.spec))
        pending_rows.append(sample)
        if len(pending_tensors) >= batch_size:
            flush()
    flush()
    return gate


def _rows_from_predictions(path: Path):
    labels = []
    probabilities = []
    decisions = []
    groups = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels.append(0 if row["label"] == "REAL" else 1)
            text = (row.get("model_score") or "").strip()
            probabilities.append(float(text) if text else np.nan)
            decisions.append(row.get("decision") or "")
            groups.append(row["filepath"])
    return labels, probabilities, decisions, groups


def main():
    args = parse_args()
    if args.probe:
        from src.probe import run_probe

        report = run_probe()
        print(json.dumps(report, indent=2))
        return 0
    if args.split != "test" and not args.allow_nontest:
        print("Refusing to score a non-test split. Thresholds are fit by calibrate.py on validation.", file=sys.stderr)
        return 2
    if not args.manifest.exists():
        blocked = {
            "status": "blocked",
            "reason": "manifest_missing",
            "manifest": str(args.manifest),
            "labeled_samples": 0,
            "metrics": None,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(blocked, indent=2), encoding="utf-8")
        print(json.dumps(blocked, indent=2))
        return 2
    rows = [row for row in read_manifest(args.manifest) if row.split == args.split]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        blocked = {"status": "blocked", "reason": f"no_{args.split}_rows", "metrics": None}
        args.output.write_text(json.dumps(blocked, indent=2), encoding="utf-8")
        print(json.dumps(blocked, indent=2))
        return 2

    gate = {}
    if args.predictions is not None:
        if args.score_unusable_faces:
            removed = _drop_unscored(args.predictions)
            print(f"rescore blank rows {removed}", flush=True)
        gate = _score_rows_in_batches(
            rows,
            args.predictions,
            max(1, args.batch_size),
            score_unusable=args.score_unusable_faces,
        )
        labels, probabilities, decisions, groups = _rows_from_predictions(args.predictions)
        latencies = []
        by_manipulation = {}
    else:
        from detect import predict_image, predict_video
        from src.media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

        labels = []
        probabilities = []
        decisions = []
        groups = []
        latencies = []
        by_manipulation = {}
        for row in rows:
            suffix = Path(row.filepath).suffix.lower()
            started = time.perf_counter()
            if suffix in IMAGE_EXTENSIONS:
                result = predict_image(row.filepath)
            elif suffix in VIDEO_EXTENSIONS:
                result = predict_video(row.filepath)
            else:
                continue
            latencies.append((time.perf_counter() - started) * 1000)
            label = 0 if row.label == "REAL" else 1
            score = result.get("calibrated_probability")
            if score is None:
                score = result.get("model_score")
            labels.append(label)
            probabilities.append(np.nan if score is None else float(score))
            decisions.append(result.get("result"))
            groups.append(row.group_id or row.source_video_id or row.filepath)
            bucket = by_manipulation.setdefault(row.manipulation_type or "unspecified", {"labels": [], "scores": []})
            bucket["labels"].append(label)
            bucket["scores"].append(probabilities[-1])

    labels_array = np.asarray(labels)
    scores_array = np.asarray(probabilities, dtype=np.float64)
    finite = np.isfinite(scores_array)
    metrics = classification_metrics(labels_array[finite], scores_array[finite]) if finite.any() else {"samples": 0}
    coverage = coverage_metrics(labels_array, scores_array, decisions)
    intervals = grouped_bootstrap_auc(labels_array[finite], scores_array[finite], np.asarray(groups)[finite]) if finite.any() else None
    dataset_table = {}
    for name, bucket in by_manipulation.items():
        y = np.asarray(bucket["labels"])
        p = np.asarray(bucket["scores"], dtype=np.float64)
        mask = np.isfinite(p)
        dataset_table[name] = classification_metrics(y[mask], p[mask]) if mask.any() else {"samples": 0}
    from src.model_registry import runtime_status

    report = {
        "status": "scored",
        "split": args.split,
        "held_out": args.split == "test",
        "metrics": metrics,
        "coverage": coverage,
        "grouped_bootstrap_auc": intervals,
        "by_manipulation": dataset_table,
        "latency_ms_mean": float(np.mean(latencies)) if latencies else None,
        "runtime": runtime_status(),
        "targets_are_not_results": {
            "in_domain_balanced_accuracy": 0.95,
            "in_domain_roc_auc": 0.97,
            "false_positive_rate": 0.05,
            "false_negative_rate": 0.05,
        },
        "score_distribution": _score_distribution(labels_array, scores_array),
        "face_gate": gate,
        "domain": "260x260_face_crops_not_ordinary_photographs_or_video",
        "plots": _plots(labels_array, scores_array, REPORTS_DIR, args.confusion) + _history_plots(REPORTS_DIR),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
