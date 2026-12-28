"""Stable JSON payload for image and video decisions."""

from __future__ import annotations

from src.preprocessing import PreprocessSpec

GRADCAM_DISCLAIMER = (
    "This heatmap shows where the classifier concentrated. "
    "It does not independently prove that the image was manipulated."
)


def empty_response(media_type: str) -> dict:
    return {
        "result": None,
        "score_type": None,
        "model_score": None,
        "calibrated_probability": None,
        "media_type": media_type,
        "faces_analyzed": 0,
        "frames_analyzed": None,
        "frames_sampled": None,
        "suspicious_timestamps": [],
        "analysis_duration_ms": None,
        "quality_warnings": [],
        "model_version": None,
        "model_input_mode": None,
        "decision_basis": None,
        "policy_validated": False,
        "thresholds_status": None,
        "preprocessing": None,
        "faces": [],
        "tracks": None,
        "aggregation": None,
        "diagnostics": None,
        "gradcam_png_base64": None,
        "gradcam_disclaimer": None,
        "message": None,
    }


def message_for(result: str, score_type: str | None) -> str:
    calibrated = score_type == "calibrated_probability"
    if result == "INVALID_MEDIA":
        return "The file could not be read as a supported image or video."
    if result == "NO_FACE":
        return "No face was detected. The file was not classified as real."
    if result == "INSUFFICIENT_EVIDENCE":
        return (
            "A face was detected, but blur, lighting, pose, or resolution failed the quality gate. "
            "No class label was assigned."
        )
    if result == "INCONCLUSIVE":
        return "The score does not meet either the real or the manipulated threshold."
    if result == "REAL":
        if calibrated:
            return (
                "The calibrated score is on the real side of the validation threshold. "
                "This is not proof the media is authentic."
            )
        return (
            "No supported manipulation was detected by the active model. "
            "The number is an uncalibrated model score, not verified confidence."
        )
    if result == "DEEPFAKE":
        if calibrated:
            return (
                "The calibrated score is on the manipulated side of the validation threshold. "
                "This is not a certainty."
            )
        return (
            "The active model scored this media as manipulated. "
            "The number is an uncalibrated model score, not verified confidence."
        )
    return "The detector could not produce a decision."


def preprocessing_payload(spec: PreprocessSpec | None) -> dict | None:
    if spec is None:
        return None
    return spec.to_dict()


def finalize(response: dict) -> dict:
    response["message"] = message_for(response.get("result"), response.get("score_type"))
    return response
