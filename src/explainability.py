"""Grad-CAM on the last convolution layer.

The heatmap is an attention picture for debugging. It is not independent
evidence of manipulation.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from src.preprocessing import iter_layers
from src.results import GRADCAM_DISCLAIMER


def _last_conv(model):
    found = None
    for layer in iter_layers(model):
        if layer.__class__.__name__ == "Conv2D":
            found = layer
    return found


def grad_cam(model, batch: np.ndarray) -> np.ndarray | None:
    tf = __import__("tensorflow", fromlist=["keras"])
    conv = _last_conv(model)
    if conv is None:
        return None
    grad_model = tf.keras.Model(model.inputs, [conv.output, model.output])
    inputs = tf.convert_to_tensor(batch)
    with tf.GradientTape() as tape:
        features, predictions = grad_model(inputs, training=False)
        score = predictions[:, 0]
    gradients = tape.gradient(score, features)
    if gradients is None:
        return None
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    cam = tf.reduce_sum(features * weights[:, None, None, :], axis=-1)
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return np.asarray(cam)[0]


def overlay_heatmap(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    resized = cv2.resize(cam.astype(np.float32), (width, height))
    heatmap = cv2.applyColorMap(np.uint8(255 * resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    base = rgb.astype(np.float32)
    if base.max() <= 1.5:
        base = base * 255.0
    mixed = np.clip(0.6 * base + 0.4 * heatmap.astype(np.float32), 0, 255)
    return mixed.astype(np.uint8)


def heatmap_base64(rgb: np.ndarray, cam: np.ndarray) -> str:
    overlay = overlay_heatmap(rgb, cam)
    encoded, buffer = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if not encoded:
        return ""
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def disclaimer() -> str:
    return GRADCAM_DISCLAIMER
