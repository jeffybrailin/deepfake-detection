"""Inference entry points used by the Flask application."""

from __future__ import annotations


def load_model():
    from src.model_registry import get_runtime

    return get_runtime().model


def predict_image(filepath: str, **kwargs) -> dict:
    from src.image_detector import predict_image_path

    return predict_image_path(filepath, **kwargs)


def predict_video(filepath: str, **kwargs) -> dict:
    from src.video_detector import predict_video_path

    return predict_video_path(filepath, **kwargs)
