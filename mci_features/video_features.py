"""Facial emotion, head pose, gaze, and blink features from video frames."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import FaceFrame

# Eye-Aspect-Ratio landmarks (MediaPipe FaceMesh 468-point indices)
# Left eye: upper=[159,145], lower=[153,144], corners=[33,133]
# Right eye: upper=[386,374], lower=[380,385], corners=[362,263]
_LEFT_EYE = {"upper": [159, 145], "lower": [153, 144], "corners": [33, 133]}
_RIGHT_EYE = {"upper": [386, 374], "lower": [380, 385], "corners": [362, 263]}

# 3-D model reference points for solvePnP head-pose estimation (nose, chin, eye corners, mouth corners)
_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),  # nose tip
        (0.0, -330.0, -65.0),  # chin
        (-225.0, 170.0, -135.0),  # left eye left corner
        (225.0, 170.0, -135.0),  # right eye right corner
        (-150.0, -150.0, -125.0),  # left mouth corner
        (150.0, -150.0, -125.0),  # right mouth corner
    ],
    dtype=np.float64,
)

_FACE_MESH_POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]  # indices matching _MODEL_POINTS

EAR_BLINK_THRESHOLD = 0.21
GAZE_AWAY_YAW_THRESHOLD = 25.0  # degrees


def _eye_aspect_ratio(landmarks: np.ndarray, eye_def: dict) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)  — Soukupová & Čech 2016."""
    upper = landmarks[eye_def["upper"]]
    lower = landmarks[eye_def["lower"]]
    corners = landmarks[eye_def["corners"]]
    vertical = np.mean(np.linalg.norm(upper - lower, axis=1))
    horizontal = np.linalg.norm(corners[0] - corners[1])
    return float(vertical / (horizontal + 1e-6))


def _head_pose(
    landmarks_2d: np.ndarray, frame_shape: tuple[int, int]
) -> tuple[float, float, float]:
    """Estimate yaw/pitch/roll via PnP from 6 landmark correspondences."""
    import cv2

    h, w = frame_shape
    focal_length = w
    camera_matrix = np.array(
        [
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1))

    image_points = landmarks_2d[_FACE_MESH_POSE_LANDMARKS].astype(np.float64)
    success, rotation_vec, _ = cv2.solvePnP(
        _MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rotation_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return float(angles[1]), float(angles[0]), float(angles[2])  # yaw, pitch, roll


def _run_deepface_emotion(face_bgr: np.ndarray) -> tuple[dict[str, float], str]:
    try:
        from deepface import DeepFace

        results = DeepFace.analyze(
            face_bgr,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        if results:
            r = results[0] if isinstance(results, list) else results
            emotions = {k: float(v) for k, v in r["emotion"].items()}
            return emotions, str(r["dominant_emotion"])
    except Exception:
        pass
    return {}, "unknown"


def extract_video_features(
    video_path: str | Path,
    *,
    sample_fps: float = 2.0,
    run_emotion: bool = True,
) -> list[FaceFrame]:
    """
    Process video at *sample_fps* and extract per-face features.

    Returns one FaceFrame per detected face per sampled frame. For a 2-person
    Zoom call this typically yields 2 entries per sampled frame (left/right tile).
    """
    try:
        import mediapipe as mp
    except ImportError:
        warnings.warn("mediapipe not installed — skipping video features")
        return []

    import cv2
    from tqdm import tqdm

    video_path = Path(video_path).resolve()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(native_fps / sample_fps))

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    all_frames: list[FaceFrame] = []
    frame_idx = 0

    pbar = tqdm(total=total_frames // frame_interval, desc="[video] Processing faces")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        timestamp = frame_idx / native_fps
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            face_landmarks_list = results.multi_face_landmarks
            face_centers = []
            for fl in face_landmarks_list:
                pts = np.array([(lm.x * w, lm.y * h) for lm in fl.landmark])
                face_centers.append(pts[:, 0].mean())

            sorted_indices = np.argsort(face_centers)

            for rank, fi in enumerate(sorted_indices):
                fl = face_landmarks_list[fi]
                pts = np.array([(lm.x * w, lm.y * h) for lm in fl.landmark])

                x_min, y_min = pts.min(axis=0).astype(int)
                x_max, y_max = pts.max(axis=0).astype(int)
                pad = 10
                x_min, y_min = max(0, x_min - pad), max(0, y_min - pad)
                x_max, y_max = min(w, x_max + pad), min(h, y_max + pad)
                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

                yaw, pitch, roll = _head_pose(pts, (h, w))

                ear_left = _eye_aspect_ratio(pts, _LEFT_EYE)
                ear_right = _eye_aspect_ratio(pts, _RIGHT_EYE)
                ear = (ear_left + ear_right) / 2.0
                is_blinking = ear < EAR_BLINK_THRESHOLD
                looking_away = abs(yaw) > GAZE_AWAY_YAW_THRESHOLD

                emotions: dict[str, float] = {}
                dominant = "unknown"
                if run_emotion:
                    face_crop = frame[y_min:y_max, x_min:x_max]
                    if face_crop.size > 0:
                        emotions, dominant = _run_deepface_emotion(face_crop)

                all_frames.append(
                    FaceFrame(
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        face_id=int(rank),
                        bbox=bbox,
                        emotions=emotions,
                        dominant_emotion=dominant,
                        head_yaw=yaw,
                        head_pitch=pitch,
                        head_roll=roll,
                        eye_aspect_ratio=ear,
                        is_blinking=is_blinking,
                        looking_away=looking_away,
                    )
                )

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    face_mesh.close()

    print(
        f"[video] {len(all_frames)} face-frame observations from "
        f"{total_frames // frame_interval} sampled frames"
    )
    return all_frames


# ---------------------------------------------------------------------------
# Aggregate per-face-id statistics
# ---------------------------------------------------------------------------


@dataclass
class FaceAggregatedFeatures:
    face_id: int
    total_observations: int = 0

    # emotion distribution (mean % across frames)
    emotion_distribution: dict[str, float] = field(default_factory=dict)
    dominant_emotion: str = "unknown"

    # head pose
    yaw_mean: float = 0.0
    yaw_std: float = 0.0
    pitch_mean: float = 0.0
    pitch_std: float = 0.0
    roll_mean: float = 0.0
    roll_std: float = 0.0

    looking_away_ratio: float = 0.0  # fraction of frames looking away
    blink_rate_per_min: float = 0.0
    mean_ear: float = 0.0

    # expressiveness = std of all emotion scores (higher = more expressive)
    expressiveness: float = 0.0


def aggregate_face_features(
    frames: list[FaceFrame],
    video_duration_sec: float,
) -> dict[int, FaceAggregatedFeatures]:
    from collections import defaultdict

    by_face: dict[int, list[FaceFrame]] = defaultdict(list)
    for f in frames:
        by_face[f.face_id].append(f)

    results: dict[int, FaceAggregatedFeatures] = {}
    for face_id, face_frames in sorted(by_face.items()):
        agg = FaceAggregatedFeatures(
            face_id=face_id, total_observations=len(face_frames)
        )

        yaws = np.array([f.head_yaw for f in face_frames])
        pitches = np.array([f.head_pitch for f in face_frames])
        rolls = np.array([f.head_roll for f in face_frames])
        agg.yaw_mean, agg.yaw_std = float(yaws.mean()), float(yaws.std())
        agg.pitch_mean, agg.pitch_std = float(pitches.mean()), float(pitches.std())
        agg.roll_mean, agg.roll_std = float(rolls.mean()), float(rolls.std())

        agg.looking_away_ratio = sum(1 for f in face_frames if f.looking_away) / len(
            face_frames
        )
        agg.blink_rate_per_min = (
            sum(1 for f in face_frames if f.is_blinking) / (video_duration_sec / 60.0)
            if video_duration_sec > 0
            else 0.0
        )
        agg.mean_ear = float(np.mean([f.eye_aspect_ratio for f in face_frames]))

        all_emotions: dict[str, list[float]] = {}
        for f in face_frames:
            for emo, score in f.emotions.items():
                all_emotions.setdefault(emo, []).append(score)
        if all_emotions:
            agg.emotion_distribution = {
                emo: float(np.mean(scores)) for emo, scores in all_emotions.items()
            }
            agg.dominant_emotion = max(
                agg.emotion_distribution, key=agg.emotion_distribution.get
            )  # type: ignore[arg-type]

            all_scores = np.concatenate([np.array(s) for s in all_emotions.values()])
            agg.expressiveness = float(all_scores.std())

        results[face_id] = agg

    return results
