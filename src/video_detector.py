"""Video sampling, tracking, and aggregation.

The segment rule is an engineering default. It is marked policy_validated
false until calibrate.py fits it on labeled videos. One high frame cannot
flip a long video. A short run of high frames is not averaged away.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import (
    MAX_SAMPLED_FRAMES,
    MAX_VIDEO_SECONDS,
    MAX_VIDEO_SIDE,
    MIN_USABLE_VIDEO_FRAMES,
    VIDEO_SAMPLE_FPS,
)
from src.decisions import decide_score
from src.face_alignment import align_face
from src.face_detector import FaceBox, FaceDetectorUnavailable, detect_faces
from src.media import open_video
from src.model_registry import declared_model_fields, get_runtime, predict_batch
from src.preprocessing import bgr_to_rgb, prepare_model_input
from src.results import empty_response, finalize


def sample_frame_indices(
    frame_count: int,
    fps: float,
    sample_fps: float = VIDEO_SAMPLE_FPS,
    max_frames: int = MAX_SAMPLED_FRAMES,
) -> np.ndarray:
    if frame_count <= 0:
        return np.array([], dtype=int)
    if fps <= 0:
        fps = sample_fps
    step = max(int(round(fps / max(sample_fps, 0.1))), 1)
    indices = list(range(0, frame_count, step))
    if len(indices) > max_frames:
        indices = np.linspace(0, frame_count - 1, max_frames, dtype=int).tolist()
    unique = sorted(set(int(index) for index in indices if 0 <= int(index) < frame_count))
    if unique and unique[-1] != frame_count - 1 and len(unique) < max_frames:
        unique.append(frame_count - 1)
    return np.array(unique, dtype=int)


def trimmed_mean(values: np.ndarray, proportion: float = 0.1) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    if len(values) < 10:
        return float(np.median(values))
    cut = int(len(values) * proportion)
    trimmed = values[cut : len(values) - cut] if cut else values
    if len(trimmed) == 0:
        return float(np.median(values))
    return float(np.mean(trimmed))


def topk_mean(values: np.ndarray, fraction: float = 0.2) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    k = max(1, int(np.ceil(len(values) * fraction)))
    return float(np.mean(values[-k:]))


def quality_weighted_mean(values: np.ndarray, qualities: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(qualities, dtype=np.float64)
    weights = np.clip(weights, 1e-3, None)
    return float(np.sum(values * weights) / np.sum(weights))


def suspicious_windows(
    scores: np.ndarray,
    timestamps: np.ndarray,
    threshold: float,
    min_length: int,
) -> list[dict]:
    scores = np.asarray(scores, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    found = []
    if min_length <= 0 or len(scores) < min_length:
        return found
    for start in range(0, len(scores) - min_length + 1):
        window = scores[start : start + min_length]
        mean_score = float(window.mean())
        if mean_score >= threshold:
            found.append(
                {
                    "start_seconds": float(timestamps[start]),
                    "end_seconds": float(timestamps[start + min_length - 1]),
                    "mean_score": mean_score,
                    "frames": int(min_length),
                }
            )
    return found


def aggregate_video_scores(
    scores: list[float],
    qualities: list[float],
    timestamps: list[float],
    *,
    real_threshold: float,
    fake_threshold: float,
    segment_threshold: float,
    min_segment_frames: int,
) -> dict:
    array = np.asarray(scores, dtype=np.float64)
    quality = np.asarray(qualities if qualities else [1.0] * len(scores), dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    finite = np.isfinite(array)
    array = array[finite]
    quality = quality[finite]
    times = times[finite]
    if len(array) == 0:
        return {
            "decision": "INCONCLUSIVE",
            "decision_score": None,
            "mean": None,
            "median": None,
            "trimmed_mean": None,
            "quality_weighted_mean": None,
            "topk_mean": None,
            "suspicious_segments": [],
            "policy_validated": False,
            "policy": "insufficient_scores",
        }
    segments = suspicious_windows(array, times, segment_threshold, min_segment_frames)
    median = float(np.median(array))
    summary = {
        "mean": float(np.mean(array)),
        "median": median,
        "trimmed_mean": trimmed_mean(array),
        "quality_weighted_mean": quality_weighted_mean(array, quality),
        "topk_mean": topk_mean(array),
        "suspicious_segments": segments,
        "policy_validated": False,
        "policy": "median_plus_unvalidated_segment_rule",
    }
    # Prefer the robust median. A contiguous suspicious window can still fire
    # so a short manipulation is not hidden by a long real prefix or suffix.
    if segments:
        summary["decision"] = "DEEPFAKE"
        summary["decision_score"] = float(max(segment["mean_score"] for segment in segments))
        return summary
    summary["decision"] = decide_score(median, real_threshold, fake_threshold)
    summary["decision_score"] = median
    return summary


def _iou(first: FaceBox, second: FaceBox) -> float:
    ax0, ay0, ax1, ay1 = first.x, first.y, first.x + first.width, first.y + first.height
    bx0, by0, bx1, by1 = second.x, second.y, second.x + second.width, second.y + second.height
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = first.width * first.height + second.width * second.height - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


@dataclass
class Track:
    track_id: int
    boxes: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    timestamps: list = field(default_factory=list)
    last_box: FaceBox | None = None

    def to_dict(self) -> dict:
        score = float(np.median(self.scores)) if self.scores else None
        return {
            "track_id": self.track_id,
            "frames": len(self.boxes),
            "timestamps": [round(float(value), 3) for value in self.timestamps],
            "median_model_score": score,
            "score_scope": "frame" if self.scores else None,
        }


def update_tracks(tracks: list[Track], faces: list[FaceBox], timestamp: float, frame_score: float | None) -> None:
    unused = set(range(len(faces)))
    for track in tracks:
        if track.last_box is None or not unused:
            continue
        best_index = max(unused, key=lambda index: _iou(track.last_box, faces[index]))
        if _iou(track.last_box, faces[best_index]) < 0.3:
            continue
        unused.remove(best_index)
        track.boxes.append(faces[best_index])
        track.last_box = faces[best_index]
        track.timestamps.append(timestamp)
        if frame_score is not None:
            track.scores.append(frame_score)
    next_id = (max((track.track_id for track in tracks), default=0) + 1)
    for index in sorted(unused):
        track = Track(track_id=next_id, last_box=faces[index])
        track.boxes.append(faces[index])
        track.timestamps.append(timestamp)
        if frame_score is not None:
            track.scores.append(frame_score)
        tracks.append(track)
        next_id += 1


def _limit_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= MAX_VIDEO_SIDE:
        return frame
    scale = MAX_VIDEO_SIDE / float(longest)
    return cv2.resize(
        frame,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _scene_change(previous: np.ndarray | None, frame: np.ndarray) -> bool:
    if previous is None:
        return False
    first = cv2.calcHist([previous], [0], None, [32], [0, 256])
    second = cv2.calcHist([frame], [0], None, [32], [0, 256])
    cv2.normalize(first, first)
    cv2.normalize(second, second)
    correlation = cv2.compareHist(first, second, cv2.HISTCMP_CORREL)
    return float(correlation) < 0.5


def predict_video_path(path: str, runtime=None) -> dict:
    started = time.perf_counter()
    response = empty_response("Video")
    capture = open_video(path)
    if capture is None:
        response["result"] = "INVALID_MEDIA"
        response["decision_basis"] = "media_validation"
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = VIDEO_SAMPLE_FPS
    duration = frame_count / fps if frame_count > 0 and fps > 0 else 0.0
    if duration > MAX_VIDEO_SECONDS:
        capture.release()
        response["result"] = "INVALID_MEDIA"
        response["decision_basis"] = "duration_limit"
        response["message_detail"] = f"Video is longer than {MAX_VIDEO_SECONDS:.0f} seconds."
        response["quality_warnings"] = ["video_duration_limit"]
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)

    indices = sample_frame_indices(frame_count, fps)
    response["frames_sampled"] = int(len(indices))
    if len(indices) == 0:
        capture.release()
        response["result"] = "INVALID_MEDIA"
        response["decision_basis"] = "media_validation"
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)

    input_mode = None
    if runtime is not None:
        input_mode = runtime.metadata.get("input_mode", "full_image")
    scores: list[float] = []
    qualities: list[float] = []
    timestamps: list[float] = []
    tracks: list[Track] = []
    usable_faces = 0
    skipped = 0
    scene_changes = 0
    previous_gray = None
    sampled_faces = 0

    pending_tensors = []
    pending_meta = []

    def flush():
        if not pending_tensors:
            return
        raw_scores = predict_batch(runtime, np.concatenate(pending_tensors, axis=0))
        for meta, raw in zip(pending_meta, raw_scores):
            calibrated = float(runtime.calibrator.apply(float(raw)))
            scores.append(calibrated if runtime.calibrator.fitted else float(raw))
            qualities.append(meta["quality"])
            timestamps.append(meta["timestamp"])
            meta["raw"] = float(raw)
            update_tracks(tracks, meta["faces"], meta["timestamp"], float(raw))
        pending_tensors.clear()
        pending_meta.clear()

    try:
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok or frame is None:
                skipped += 1
                continue
            frame = _limit_frame(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if _scene_change(previous_gray, gray):
                scene_changes += 1
            previous_gray = gray
            try:
                faces = detect_faces(frame)
            except FaceDetectorUnavailable as error:
                capture.release()
                response["result"] = "INCONCLUSIVE"
                response["quality_warnings"] = [str(error)]
                response["decision_basis"] = "face_detector_unavailable"
                response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
                return finalize(response)
            usable = [face for face in faces if face.usable]
            sampled_faces += len(faces)
            if not usable:
                continue
            usable_faces += len(usable)
            timestamp = float(frame_index) / fps
            quality = float(np.mean([face.blur for face in usable]))
            if runtime is None:
                runtime = get_runtime()
                input_mode = runtime.metadata.get("input_mode", "full_image")
            if input_mode == "aligned_face":
                for face in usable:
                    crop = align_face(frame, face, runtime.spec.image_size)
                    pending_tensors.append(prepare_model_input(bgr_to_rgb(crop), runtime.spec))
                    pending_meta.append(
                        {"quality": quality, "timestamp": timestamp, "faces": [face]}
                    )
            else:
                pending_tensors.append(prepare_model_input(bgr_to_rgb(frame), runtime.spec))
                pending_meta.append(
                    {"quality": quality, "timestamp": timestamp, "faces": usable}
                )
            if len(pending_tensors) >= 8:
                flush()
        flush()
    finally:
        capture.release()

    response["frames_analyzed"] = len(scores)
    response["faces_analyzed"] = usable_faces
    if runtime is None:
        if skipped:
            response["quality_warnings"].append(f"unreadable_frames:{skipped}")
        if sampled_faces == 0:
            response["result"] = "NO_FACE"
            response["decision_basis"] = "face_gate"
        else:
            response["result"] = "INSUFFICIENT_EVIDENCE"
            response["decision_basis"] = "insufficient_usable_frames"
            response["quality_warnings"].append("insufficient_usable_frames")
        response.update(declared_model_fields())
        response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
        return finalize(response)
    response["model_version"] = runtime.metadata.get("model_version")
    response["model_input_mode"] = input_mode
    response["preprocessing"] = runtime.spec.to_dict()
    response["thresholds_status"] = runtime.thresholds.get("status")
    response["tracks"] = [track.to_dict() for track in tracks]
    video_thresholds = runtime.thresholds.get("video") or {}
    real_threshold = float(video_thresholds.get("real_threshold", 0.5))
    fake_threshold = float(video_thresholds.get("fake_threshold", 0.5))
    segment_threshold = float(video_thresholds.get("segment_fake_threshold", 0.65))
    min_segment = int(video_thresholds.get("min_segment_frames", 3))
    # A very short clip cannot form a 3-frame window. Fall back to the median rule.
    if len(scores) < min_segment:
        min_segment = len(scores) + 1
    summary = aggregate_video_scores(
        scores,
        qualities,
        timestamps,
        real_threshold=real_threshold,
        fake_threshold=fake_threshold,
        segment_threshold=segment_threshold,
        min_segment_frames=min_segment,
    )
    response["aggregation"] = summary
    response["policy_validated"] = False
    response["suspicious_timestamps"] = summary["suspicious_segments"]
    response["score_type"] = runtime.calibrator.score_type
    if skipped:
        response["quality_warnings"].append(f"unreadable_frames:{skipped}")
    if scene_changes:
        response["quality_warnings"].append(f"scene_changes:{scene_changes}")
    if len(scores) < MIN_USABLE_VIDEO_FRAMES:
        if sampled_faces == 0:
            response["result"] = "NO_FACE"
            response["decision_basis"] = "face_gate"
        else:
            response["result"] = "INSUFFICIENT_EVIDENCE"
            response["decision_basis"] = "insufficient_usable_frames"
            response["quality_warnings"].append("insufficient_usable_frames")
    elif len(scores) < 3:
        response["quality_warnings"].append("low_temporal_evidence")
        response["result"] = summary["decision"]
        response["decision_basis"] = summary["policy"]
        response["model_score"] = summary.get("median")
        if runtime.calibrator.fitted:
            response["calibrated_probability"] = summary.get("decision_score")
    else:
        response["result"] = summary["decision"]
        response["decision_basis"] = summary["policy"]
        response["model_score"] = summary.get("median")
        if runtime.calibrator.fitted:
            response["calibrated_probability"] = summary.get("decision_score")
    response["analysis_duration_ms"] = (time.perf_counter() - started) * 1000
    return finalize(response)
