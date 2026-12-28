"""Baseline CNN and transfer-learning builders.

Building an architecture does not train it and does not replace
model/deepfake_model.keras. ImageNet weights are downloaded only when the
caller passes weights='imagenet'.
"""

from __future__ import annotations

import numpy as np

from src.preprocessing import (
    PreprocessSpec,
    baseline_spec,
    model_expects_unnormalized_pixels,
)
from src.runtime import import_tensorflow

ARCHITECTURES = {
    "baseline": {"image_size": (224, 224), "class_name": None},
    "efficientnetv2b0": {"image_size": (224, 224), "class_name": "EfficientNetV2B0"},
    "xception": {"image_size": (299, 299), "class_name": "Xception"},
    "convnext_tiny": {"image_size": (224, 224), "class_name": "ConvNeXtTiny"},
    "mobilenetv3": {"image_size": (224, 224), "class_name": "MobileNetV3Small"},
}

EXTERNAL_PREPROCESS = {
    "xception": "tensorflow.keras.applications.xception.preprocess_input",
}


def build_baseline(input_shape: tuple[int, int, int] = (224, 224, 3)):
    tf = import_tensorflow()
    layers = tf.keras.layers
    model = tf.keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Rescaling(1.0 / 255.0),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid", dtype="float32"),
        ]
    )
    return model, baseline_spec((input_shape[0], input_shape[1]))


def _classification_head(features, dropout: float):
    tf = import_tensorflow()
    layers = tf.keras.layers
    pooled = layers.GlobalAveragePooling2D()(features)
    normalized = layers.BatchNormalization()(pooled)
    hidden = layers.Dense(256, activation="relu")(normalized)
    dropped = layers.Dropout(dropout)(hidden)
    return layers.Dense(1, activation="sigmoid", dtype="float32")(dropped)


def build_transfer(
    architecture: str,
    weights: str | None = None,
    dropout: float = 0.4,
):
    if architecture not in ARCHITECTURES or architecture == "baseline":
        raise ValueError(f"Unsupported transfer architecture: {architecture}")
    tf = import_tensorflow()
    description = ARCHITECTURES[architecture]
    image_size = description["image_size"]
    applications = tf.keras.applications
    constructor = getattr(applications, description["class_name"])
    backbone = constructor(
        include_top=False,
        weights=weights,
        input_shape=(image_size[0], image_size[1], 3),
    )
    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
    features = backbone(inputs)
    outputs = _classification_head(features, dropout)
    model = tf.keras.Model(inputs, outputs, name=architecture)
    # ConvNeXtTiny is included even if layer inspection misses PreStem.
    # Its official preprocess_input does nothing, and PreStem expects 0-255.
    if model_expects_unnormalized_pixels(model) or architecture == "convnext_tiny":
        spec = PreprocessSpec(
            image_size=image_size,
            color="RGB",
            dtype="float32",
            pixel_min=0.0,
            pixel_max=255.0,
            scale_mode="model_internal",
            internal_rescaling=True,
            applied_external_normalization=False,
        )
    elif architecture == "xception":
        spec = PreprocessSpec(
            image_size=image_size,
            color="RGB",
            dtype="float32",
            pixel_min=-1.0,
            pixel_max=1.0,
            scale_mode="xception",
            internal_rescaling=False,
            applied_external_normalization=True,
        )
    else:
        spec = PreprocessSpec(
            image_size=image_size,
            color="RGB",
            dtype="float32",
            pixel_min=0.0,
            pixel_max=255.0,
            scale_mode="keras_preprocess",
            keras_preprocess=EXTERNAL_PREPROCESS.get(architecture),
            internal_rescaling=False,
            applied_external_normalization=True,
        )
    return model, spec, backbone


def compile_model(
    model,
    learning_rate: float,
    loss: str = "binary_crossentropy",
    optimizer_name: str = "adamw",
):
    tf = import_tensorflow()
    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name == "adamw":
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-4,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def binary_focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    """Optional loss. It is not the default: no dataset here has justified it."""

    tf = import_tensorflow()

    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
        y_true = tf.cast(y_true, tf.float32)
        cross_entropy = -(
            y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        alpha_t = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)
        return tf.reduce_mean(alpha_t * tf.pow(1.0 - p_t, gamma) * cross_entropy)

    return loss


def set_backbone_trainable(backbone, unfreeze_last: int | None) -> int:
    """Freeze the backbone, or unfreeze its last blocks and keep BatchNorm fixed."""

    tf = import_tensorflow()
    if unfreeze_last is None:
        backbone.trainable = False
    else:
        backbone.trainable = True
        cutoff = max(0, len(backbone.layers) - int(unfreeze_last))
        for layer in backbone.layers[:cutoff]:
            layer.trainable = False
        for layer in backbone.layers[cutoff:]:
            layer.trainable = True
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return int(sum(int(np.prod(weight.shape)) for weight in backbone.trainable_weights))
