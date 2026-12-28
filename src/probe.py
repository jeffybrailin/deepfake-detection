"""Controlled probe of the saved baseline. This is not a labeled evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import REPORTS_DIR
from src.model_registry import get_runtime, predict_batch
from src.preprocessing import prepare_model_input, resize_bilinear
from src.runtime import configure_tensorflow


def _legacy_double_normalized(model, rgb: np.ndarray, image_size) -> float:
    resized = resize_bilinear(rgb, image_size).astype(np.float32) / 255.0
    batch = np.expand_dims(resized, axis=0).astype(np.float32)
    return float(predict_batch_direct(model, batch))


def predict_batch_direct(model, batch: np.ndarray) -> float:
    prediction = model(batch, training=False)
    return float(np.asarray(prediction, dtype=np.float64).reshape(-1)[0])


def run_probe(output_path: Path | None = None) -> dict:
    hardware = configure_tensorflow(False)
    runtime = get_runtime()
    probes = {
        "black": np.zeros((64, 64, 3), dtype=np.uint8),
        "white": np.full((64, 64, 3), 255, dtype=np.uint8),
        "gray": np.full((64, 64, 3), 127, dtype=np.uint8),
        "red": np.zeros((64, 64, 3), dtype=np.uint8),
        "noise": np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8),
    }
    probes["red"][:, :, 0] = 255
    rows = []
    for name, image in probes.items():
        correct = prepare_model_input(image, runtime.spec)
        correct_score = float(predict_batch(runtime, correct)[0])
        legacy_score = _legacy_double_normalized(runtime.model, image, runtime.spec.image_size)
        rows.append(
            {
                "probe": name,
                "corrected_input_min": float(correct.min()),
                "corrected_input_max": float(correct.max()),
                "corrected_input_dtype": str(correct.dtype),
                "corrected_score": correct_score,
                "legacy_double_normalized_score": legacy_score,
                "absolute_difference": abs(correct_score - legacy_score),
            }
        )
    report = {
        "kind": "synthetic_probe_not_a_labeled_evaluation",
        "labeled_samples": 0,
        "labeled_evaluation": "blocked_no_dataset_in_repository",
        "model_path": str(runtime.model_path),
        "model_version": runtime.metadata.get("model_version"),
        "parameter_count": int(runtime.model.count_params()),
        "input_shape": list(runtime.model.input_shape),
        "preprocessing": runtime.spec.to_dict(),
        "class_mapping": runtime.metadata.get("class_mapping"),
        "class_mapping_verified_against_training_labels": False,
        "hardware": hardware,
        "probes": rows,
        "note": (
            "Scores are sigmoid outputs on synthetic images. "
            "They are not accuracy, precision, or confidence."
        ),
    }
    destination = Path(output_path or (REPORTS_DIR / "baseline_probe.json"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Model comparison",
        "",
        "The active detector is the original baseline CNN. No transfer model has been trained in this workspace.",
        "",
        f"Parameter count: {report['parameter_count']}",
        f"Input shape: {report['input_shape']}",
        "",
        "Synthetic probe scores are sigmoid outputs, not accuracy.",
        "",
        "| Probe | Corrected score | Legacy double-normalized score | Absolute difference |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['probe']} | {row['corrected_score']:.6f} | {row['legacy_double_normalized_score']:.6f} | {row['absolute_difference']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Labeled before/after accuracy is not available. The repository has no labeled dataset.",
            "EfficientNetV2B0, Xception, ConvNeXtTiny, and MobileNetV3Small can be built by train_model.py. They are not trained and are not deployed.",
            "",
        ]
    )
    (destination.parent / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return report
