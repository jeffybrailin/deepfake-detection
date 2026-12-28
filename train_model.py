"""Train the baseline CNN or a transfer model.

Nothing in this script overwrites model/deepfake_model.keras unless
--replace-active is passed, and even then the previous file is copied to
model/rollback first. An untrained architecture is never saved as the
active detector.

PowerShell:
    python train_model.py --manifest dataset\\manifest.csv --architecture efficientnetv2b0

Colab:
    !python train_model.py --manifest /content/dataset/manifest.csv --architecture efficientnetv2b0 --batch-size 16 --mixed-precision
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import (
    BASELINE_MODEL_PATH,
    BATCH_SIZE,
    CANDIDATE_DIR,
    EARLY_STOP_PATIENCE,
    MODEL_DIR,
    REPORTS_DIR,
    SEED,
    STAGE1_EPOCHS,
    STAGE1_LR,
    STAGE2_EPOCHS,
    STAGE2_LR,
    UNFREEZE_LAYERS,
)
from src.dataset import read_manifest
from src.model_builder import (
    ARCHITECTURES,
    binary_focal_loss,
    build_baseline,
    build_transfer,
    compile_model,
    set_backbone_trainable,
)
from src.preprocessing import prepare_model_input
from src.runtime import configure_tensorflow, set_seeds


def parse_args():
    parser = argparse.ArgumentParser(description="Train a deepfake classifier.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifest.csv"))
    parser.add_argument("--architecture", choices=sorted(ARCHITECTURES), default="efficientnetv2b0")
    parser.add_argument("--input-mode", choices=["full_image", "aligned_face"], default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--stage1-epochs", type=int, default=STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=STAGE2_EPOCHS)
    parser.add_argument("--stage1-lr", type=float, default=STAGE1_LR)
    parser.add_argument("--stage2-lr", type=float, default=STAGE2_LR)
    parser.add_argument("--unfreeze-layers", type=int, default=UNFREEZE_LAYERS)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--weights", default="imagenet", help="imagenet or none")
    parser.add_argument("--focal-loss", action="store_true", help="Off by default. Not experimentally justified here.")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replace-active", action="store_true", help="Replace the active model after copying it to model/rollback.")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _load_rgb(path: str, input_mode: str, image_size):
    import cv2

    from src.face_alignment import align_face
    from src.face_detector import detect_faces
    from src.media import load_image_bgr
    from src.preprocessing import bgr_to_rgb

    image = load_image_bgr(path)
    if image is None:
        return None
    if input_mode == "aligned_face":
        usable = [face for face in detect_faces(image) if face.usable]
        if not usable:
            return None
        image = align_face(image, usable[0], image_size)
    return bgr_to_rgb(image)


def _dataset(paths, labels, spec, input_mode, augment, batch_size, seed):
    import tensorflow as tf

    from src.augmentation import augment_rgb

    def load(path, label):
        def _py(path_tensor, label_tensor):
            file_path = path_tensor.numpy().decode("utf-8")
            rgb = _load_rgb(file_path, input_mode, spec.image_size)
            if rgb is None:
                image = np.zeros((*spec.image_size, 3), dtype=np.float32)
                return image, np.float32(-1)
            if augment:
                rgb = augment_rgb(rgb, np.random.default_rng())
            batch = prepare_model_input(rgb, spec)
            return batch[0], np.float32(label_tensor.numpy())

        image, out_label = tf.py_function(_py, [path, label], [tf.float32, tf.float32])
        image.set_shape((*spec.image_size, 3))
        out_label.set_shape(())
        return image, out_label

    dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if augment:
        dataset = dataset.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.filter(lambda image, label: label >= 0)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def _class_weights(labels: list[int]) -> dict:
    labels = np.asarray(labels)
    weights = {}
    for class_index in (0, 1):
        count = max(1, int((labels == class_index).sum()))
        weights[class_index] = float(len(labels) / (2.0 * count))
    return weights


def _save_metadata(path: Path, spec, architecture: str, input_mode: str, samples: dict, weights: str):
    payload = {
        "model_version": f"{architecture}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
        "file": path.name,
        "architecture": architecture,
        "trained": True,
        "imagenet_weights": weights,
        "input_mode": input_mode,
        "input_shape": [spec.image_size[0], spec.image_size[1], 3],
        "output_activation": "sigmoid",
        "class_mapping": {"REAL": 0, "FAKE": 1},
        "class_mapping_source": "config.CLASS_NAMES order. Positive sigmoid output is FAKE.",
        "preprocessing": spec.to_dict(),
        "training_samples": samples,
        "note": "This file records a training run. Metrics belong in reports/evaluation_metrics.json.",
    }
    metadata_path = path.with_name(path.name.replace(".keras", ".metadata.json"))
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    args = parse_args()
    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}", file=sys.stderr)
        print("Run python prepare_dataset.py after placing a licensed dataset in dataset/raw.", file=sys.stderr)
        print("No model file was written.", file=sys.stderr)
        return 2
    samples = read_manifest(args.manifest)
    splits = {
        name: [sample for sample in samples if sample.split == name]
        for name in ("train", "validation", "test")
    }
    if not splits["train"] or not splits["validation"]:
        print("Training requires both train and validation rows in the manifest.", file=sys.stderr)
        print("No model file was written.", file=sys.stderr)
        return 2
    for split_name in ("train", "validation"):
        present = {row.label for row in splits[split_name]}
        if present != {"REAL", "FAKE"}:
            print(
                f"{split_name} must contain both REAL and FAKE. Found {sorted(present)}. No model file was written.",
                file=sys.stderr,
            )
            return 2
    input_mode = args.input_mode
    if input_mode is None:
        input_mode = "full_image" if args.architecture == "baseline" else "aligned_face"
    hardware = configure_tensorflow(args.mixed_precision)
    set_seeds(args.seed)
    print(json.dumps({"hardware": hardware, "input_mode": input_mode, "train": len(splits["train"]), "validation": len(splits["validation"])}, indent=2))

    weights = None if args.weights == "none" else args.weights
    backbone = None
    if args.architecture == "baseline":
        model, spec = build_baseline()
    else:
        try:
            model, spec, backbone = build_transfer(args.architecture, weights=weights)
        except Exception as error:
            print(f"Could not build {args.architecture} with weights={weights}: {error}", file=sys.stderr)
            print("No model file was written. Pass --weights none only for a deliberate random initialization.", file=sys.stderr)
            return 2

    loss = binary_focal_loss() if args.focal_loss else "binary_crossentropy"
    if backbone is not None:
        set_backbone_trainable(backbone, None)
    compile_model(model, args.stage1_lr, loss)

    def arrays(split_name):
        rows = splits[split_name]
        paths = [row.filepath for row in rows]
        labels = [0 if row.label == "REAL" else 1 for row in rows]
        return paths, labels

    train_paths, train_labels = arrays("train")
    val_paths, val_labels = arrays("validation")
    usable_train = sum(_load_rgb(path, input_mode, spec.image_size) is not None for path in train_paths)
    usable_val = sum(_load_rgb(path, input_mode, spec.image_size) is not None for path in val_paths)
    print(json.dumps({"usable_train_images": usable_train, "usable_validation_images": usable_val, "input_mode": input_mode}))
    if usable_train == 0 or usable_val == 0:
        print("No usable training or validation images after loading and the face gate.", file=sys.stderr)
        print("No model file was written.", file=sys.stderr)
        return 2
    output = args.output or (CANDIDATE_DIR / f"{args.architecture}.keras")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and output.exists():
        from src.runtime import import_tensorflow

        tf = import_tensorflow()
        model.load_weights(output)
        print(f"Resumed weights from {output}")

    import tensorflow as tf

    history_path = REPORTS_DIR / "training_history.csv"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc",
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            output,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(history_path),
    ]
    try:
        callbacks.append(
            tf.keras.callbacks.TensorBoard(log_dir=str(REPORTS_DIR / "tensorboard" / args.architecture))
        )
    except Exception as error:
        print(f"TensorBoard callback is unavailable: {error}")

    train_data = _dataset(train_paths, train_labels, spec, input_mode, True, args.batch_size, args.seed)
    val_data = _dataset(val_paths, val_labels, spec, input_mode, False, args.batch_size, args.seed)
    class_weight = _class_weights(train_labels)
    epochs = args.stage1_epochs if backbone is not None else args.stage1_epochs
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )
    completed = len(history.history.get("loss", []))
    if backbone is not None and args.stage2_epochs > 0:
        trainable = set_backbone_trainable(backbone, args.unfreeze_layers)
        compile_model(model, args.stage2_lr, loss)
        print(f"Stage 2 trainable backbone parameters: {trainable}")
        history_2 = model.fit(
            train_data,
            validation_data=val_data,
            epochs=args.stage2_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )
        completed += len(history_2.history.get("loss", []))
    model.save(output)
    history_payload = {
        "architecture": args.architecture,
        "optimizer": "adamw",
        "stage1_epochs_requested": args.stage1_epochs,
        "stage2_epochs_requested": args.stage2_epochs,
        "epochs_completed": completed,
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
    }
    if backbone is not None and args.stage2_epochs > 0:
        history_payload["stage2_history"] = {
            key: [float(value) for value in values] for key, values in history_2.history.items()
        }
    history_json = REPORTS_DIR / f"{args.architecture}_training_history.json"
    history_json.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    if args.architecture == "efficientnetv2b0":
        alias_csv = REPORTS_DIR / "efficientnet_training.csv"
        alias_json = REPORTS_DIR / "efficientnet_training_history.json"
        if history_path.exists():
            alias_csv.write_bytes(history_path.read_bytes())
        alias_json.write_text(history_json.read_text(encoding="utf-8"), encoding="utf-8")
    metadata = _save_metadata(
        output,
        spec,
        args.architecture,
        input_mode,
        {
            "train_rows": len(train_paths),
            "validation_rows": len(val_paths),
            "epochs_completed": completed,
            "test_rows_not_used": len(splits["test"]),
        },
        args.weights,
    )
    print(f"Saved candidate model to {output}")
    print(f"Epochs completed: {completed}")
    if args.replace_active:
        rollback = MODEL_DIR / "rollback"
        rollback.mkdir(parents=True, exist_ok=True)
        if BASELINE_MODEL_PATH.exists():
            target = rollback / BASELINE_MODEL_PATH.name
            if not target.exists():
                shutil.copy2(BASELINE_MODEL_PATH, target)
                print(f"Copied the previous active model to {target}")
        shutil.copy2(output, BASELINE_MODEL_PATH)
        print("Active model replaced. Set DEEPFAKE_MODEL to roll back if needed.")
    else:
        print("Active model was not replaced. The original baseline is still model/deepfake_model.keras.")
    print(json.dumps(metadata["training_samples"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
