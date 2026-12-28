"""Train an EfficientNetV2-B0 head on cached backbone features.

The backbone stays frozen. ImageNet weights are required for the saved
candidate. A failed weight download does not produce this file.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.augmentation import augment_rgb
from src.dataset import read_manifest
from src.model_builder import build_transfer, compile_model, set_backbone_trainable
from src.preprocessing import prepare_model_input
from src.runtime import configure_tensorflow, set_seeds

OUTPUT = ROOT / "model" / "checkpoints" / "efficientnet_pilot.keras"
HISTORY = ROOT / "reports" / "efficientnet_pilot_history.json"
CACHE = ROOT / "dataset" / "cache" / "efficientnet_pilot_features.npz"


def _rss_peak() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return int(counters.PeakWorkingSetSize)
    except Exception:
        return None


def _tensor(path: str, spec, rng, augment: bool):
    import cv2

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if augment:
        rgb = augment_rgb(rgb, rng)
    return prepare_model_input(rgb, spec)


def _collect(samples, spec, extractor, augment: bool, batch_size: int, seed: int):
    rng = np.random.default_rng(seed)
    features = []
    labels = []
    batch = []
    batch_labels = []

    def flush():
        if not batch:
            return
        predicted = extractor.predict(np.concatenate(batch, axis=0), verbose=0)
        features.append(np.asarray(predicted, dtype=np.float32))
        labels.extend(batch_labels)
        batch.clear()
        batch_labels.clear()

    for sample in samples:
        tensor = _tensor(sample.filepath, spec, rng, augment)
        if tensor is None:
            continue
        batch.append(tensor)
        batch_labels.append(0 if sample.label == "REAL" else 1)
        if len(batch) >= batch_size:
            flush()
    flush()
    if not features:
        return np.zeros((0, 1), np.float32), np.zeros((0,), np.int32)
    return np.concatenate(features, axis=0), np.asarray(labels, dtype=np.int32)


def main():
    import sys

    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dataset" / "manifest_pilot_balanced.csv"
    samples = read_manifest(manifest)
    splits = {name: [sample for sample in samples if sample.split == name] for name in ("train", "validation")}
    for name in ("train", "validation"):
        present = {sample.label for sample in splits[name]}
        if present != {"REAL", "FAKE"}:
            raise SystemExit(f"{name} classes are {sorted(present)}. No candidate was written.")
    started = time.perf_counter()
    hardware = configure_tensorflow(False)
    set_seeds(42)
    try:
        model, spec, backbone = build_transfer("efficientnetv2b0", weights="imagenet")
    except Exception as error:
        blocker = {
            "status": "blocked",
            "reason": "imagenet_weights_unavailable",
            "error": str(error),
            "candidate_written": False,
        }
        HISTORY.write_text(json.dumps(blocker, indent=2), encoding="utf-8")
        print(json.dumps(blocker), flush=True)
        return 2
    set_backbone_trainable(backbone, None)
    import tensorflow as tf

    pooling = model.layers[2]
    if pooling.__class__.__name__ != "GlobalAveragePooling2D":
        raise SystemExit(f"Unexpected pooling layer: {pooling.__class__.__name__}")
    extractor = tf.keras.Model(model.input, pooling.output)
    train_clean_x, train_clean_y = _collect(splits["train"], spec, extractor, False, 16, 42)
    train_aug_x, train_aug_y = _collect(splits["train"], spec, extractor, True, 16, 43)
    val_x, val_y = _collect(splits["validation"], spec, extractor, False, 16, 42)
    if min(len(train_clean_y), len(val_y)) == 0 or len(np.unique(train_clean_y)) < 2:
        raise SystemExit("Feature extraction produced an empty or one-class set. No candidate was written.")
    train_x = np.concatenate([train_clean_x, train_aug_x], axis=0)
    train_y = np.concatenate([train_clean_y, train_aug_y], axis=0)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y)
    head = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(train_x.shape[1],)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(1, activation="sigmoid", dtype="float32"),
        ]
    )
    compile_model(head, 0.001)
    counts = np.bincount(train_y, minlength=2)
    class_weight = {index: float(len(train_y) / (2.0 * max(1, int(count)))) for index, count in enumerate(counts)}
    history = head.fit(
        train_x,
        train_y,
        validation_data=(val_x, val_y),
        epochs=3,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=2, restore_best_weights=True)
        ],
    )
    source_layers = [layer for layer in head.layers if layer.__class__.__name__ != "InputLayer"]
    dest_layers = model.layers[3:]
    if len(source_layers) != len(dest_layers):
        raise SystemExit(f"Head layer mismatch: {[layer.name for layer in source_layers]} vs {[layer.name for layer in dest_layers]}")
    for source, dest in zip(source_layers, dest_layers):
        if source.get_weights():
            dest.set_weights(source.get_weights())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT)
    payload = {
        "status": "pilot_head_trained",
        "production_ready": False,
        "architecture": "efficientnetv2b0",
        "weights": "imagenet",
        "backbone_frozen": True,
        "feature_cache": str(CACHE),
        "epochs_completed": len(history.history.get("loss", [])),
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        "train_features": int(len(train_y)),
        "validation_features": int(len(val_y)),
        "augmentation": "one_augmented_view_cached_with_the_clean_view",
        "output": str(OUTPUT),
        "duration_seconds": round(time.perf_counter() - started, 1),
        "peak_working_set_bytes": _rss_peak(),
        "hardware": hardware,
        "active_model_unchanged": "model/deepfake_model.keras",
    }
    HISTORY.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "epochs_completed": payload["epochs_completed"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
