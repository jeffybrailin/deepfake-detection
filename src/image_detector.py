"""Image decisions.

The active baseline was trained on full frames resized to 224x224. When that
model is loaded, a detected face gates the decision, and the score is computed
on the full frame. Aligned crops are scored only for a model whose metadata
says input_mode is aligned_face, which is the mode the trainer writes after a
face-crop training run.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from src.decisions import decide_media
from src.diagnostics import forensic_summary
from src.face_alignment import align_face
from src.face_detector import FaceDetectorUnavailable, detect_faces
from src.media import load_image_bgr
from src.model_registry import declared_model_fields, get_runtime, predict_batch
from src.preprocessing import bgr_to_rgb, prepare_model_input
from src.results import empty_response, finalize


def _thresholds(runtime, kind: str) -> tuple[float, float]:
    block = runtime.thresholds.get(kind) or runtime.thresholds.get("image") or {}
    return float(block.get("real_threshold", 0.5)), float(block.get("fake_threshold", 0.5))


def _score_tensors(runtime, tensors: list[np.ndarray]) -> np.ndarray:
    batch = np.concatenate(tensors, axis=0)
    return predict_batch(runtime, batch)


def predict_image_array(
    image_bgr: np.ndarray,
    *,
    explain: bool = False,
    include_diagnostics: bool = False,
    runtime=None,
) -> dict:
    started = time.perf_counter()
    response = empty_response("Image")
    if image_bgr is None or image_bgr.size == 0:
        response["result"] = "INVALID_MEDIA"
        response["decision_basis"] = "media_validation"
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)

    try:
        faces = detect_faces(image_bgr)
    except FaceDetectorUnavailable as error:
        response["result"] = "INCONCLUSIVE"
        response["decision_basis"] = "face_detector_unavailable"
        response["quality_warnings"] = [str(error)]
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)

    usable = [face for face in faces if face.usable]
    response["faces"] = [face.to_dict() for face in faces]
    response["faces_analyzed"] = len(usable)
    warnings = sorted({warning for face in faces for warning in face.warnings})
    response["quality_warnings"] = warnings

    if not faces or not usable:
        response["result"] = decide_media(
            None,
            0.5,
            0.5,
            media_valid=True,
            face_count=len(faces),
            usable_face_count=len(usable),
        )
        response["decision_basis"] = "face_gate"
        response.update(declared_model_fields())
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)

    if runtime is None:
        runtime = get_runtime()
    response["model_version"] = runtime.metadata.get("model_version")
    response["model_input_mode"] = runtime.metadata.get("input_mode", "full_image")
    response["preprocessing"] = runtime.spec.to_dict()
    response["thresholds_status"] = runtime.thresholds.get("status")
    response["policy_validated"] = bool(runtime.thresholds.get("policy_validated", False))
    real_threshold, fake_threshold = _thresholds(runtime, "image")
    input_mode = response["model_input_mode"]

    if input_mode == "aligned_face":
        crops = [align_face(image_bgr, face, runtime.spec.image_size) for face in usable]
        tensors = [prepare_model_input(bgr_to_rgb(crop), runtime.spec) for crop in crops]
        raw_scores = _score_tensors(runtime, tensors)
        calibrated = np.array([runtime.calibrator.apply(float(score)) for score in raw_scores])
        for face_dict, raw, score in zip(
            [item for item in response["faces"] if item["usable"]],
            raw_scores,
            calibrated,
        ):
            face_dict["model_score"] = float(raw)
            face_dict["calibrated_probability"] = float(score) if runtime.calibrator.fitted else None
            face_dict["used_for_decision"] = True
        # A manipulated face should not disappear because another face scores real.
        decision_score = float(np.max(calibrated))
        response["decision_basis"] = "per_face_max"
        response["model_score"] = float(np.max(raw_scores))
        graded = crops[int(np.argmax(raw_scores))]
        graded_rgb = bgr_to_rgb(graded)
        tensor_for_cam = tensors[int(np.argmax(raw_scores))]
    else:
        rgb = bgr_to_rgb(image_bgr)
        tensor_for_cam = prepare_model_input(rgb, runtime.spec)
        raw = float(_score_tensors(runtime, [tensor_for_cam])[0])
        decision_score = float(runtime.calibrator.apply(raw))
        response["model_score"] = raw
        response["decision_basis"] = "full_frame_after_face_gate"
        graded_rgb = cv2.resize(
            rgb,
            (runtime.spec.image_size[1], runtime.spec.image_size[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        for face_dict in response["faces"]:
            face_dict["used_for_decision"] = False
            face_dict["note"] = (
                "The active model was trained on full frames. "
                "This face was not scored independently."
            )

    if not np.isfinite(decision_score):
        response["result"] = "INCONCLUSIVE"
        response["quality_warnings"] = warnings + ["non_finite_model_score"]
    else:
        response["result"] = decide_media(
            decision_score,
            real_threshold,
            fake_threshold,
            media_valid=True,
            face_count=len(faces),
            usable_face_count=len(usable),
        )
    response["score_type"] = runtime.calibrator.score_type
    if runtime.calibrator.fitted:
        response["calibrated_probability"] = float(decision_score)
    if include_diagnostics:
        response["diagnostics"] = forensic_summary(bgr_to_rgb(image_bgr))
    if explain:
        try:
            from src.explainability import disclaimer, grad_cam, heatmap_base64

            cam = grad_cam(runtime.model, tensor_for_cam)
            if cam is not None:
                response["gradcam_png_base64"] = heatmap_base64(graded_rgb, cam)
                response["gradcam_disclaimer"] = disclaimer()
        except Exception:
            response["quality_warnings"] = list(response["quality_warnings"]) + ["gradcam_failed"]
    response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
    return finalize(response)


def predict_image_path(path: str, **kwargs) -> dict:
    image = load_image_bgr(path)
    if image is None:
        response = empty_response("Image")
        response["result"] = "INVALID_MEDIA"
        response["decision_basis"] = "media_validation"
        response["analysis_duration_ms"] = 0
        return finalize(response)
    return predict_image_array(image, **kwargs)
