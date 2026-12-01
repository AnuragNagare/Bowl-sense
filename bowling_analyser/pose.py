"""Pose extraction from video with MediaPipe.

Two backends, same output:
* ``legacy``: ``mp.solutions.pose`` (mediapipe <= 0.10.14, Python <= 3.12). The model ships inside
  the wheel, so nothing is downloaded.
* ``tasks``: ``PoseLandmarker`` (newer mediapipe). The model file is downloaded once to ``models/``.

MediaPipe's own temporal smoothing is switched off because it adds lag right where we care
(the fast arm swing). We smooth ourselves in ``smooth.py`` with a known filter.
"""
from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np

from .landmarks import N_LANDMARKS
from .types import PoseSequence

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task")


def _pick_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    import mediapipe as mp
    return "legacy" if hasattr(mp, "solutions") else "tasks"


def _model_path(variant: str, model_dir: str) -> str:
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, f"pose_landmarker_{variant}.task")
    if not os.path.exists(path):
        try:
            urllib.request.urlretrieve(MODEL_URL.format(variant=variant), path)
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            raise RuntimeError(
                f"could not download the MediaPipe pose model ({variant}) from {MODEL_URL.format(variant=variant)}: {e}. "
                f"Check your internet connection, or download the file yourself and save it as {path}") from e
    return path


def extract_poses(video: str, backend: str = "auto", complexity: int = 2,
                  model_dir: str = "models", progress=None) -> PoseSequence:
    """Run pose estimation on every frame. Missing detections become NaN rows.

    complexity: 0 lite, 1 full, 2 heavy. Heavy is the most robust on fast limbs; it is fine
    offline (a few frames per second on CPU).
    """
    import mediapipe as mp

    backend = _pick_backend(backend)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if backend == "legacy":
        def make(c):
            return mp.solutions.pose.Pose(static_image_mode=False, model_complexity=c,
                                          smooth_landmarks=False, min_detection_confidence=0.5,
                                          min_tracking_confidence=0.5)
        try:
            pose = make(complexity)
        except Exception as e:                 # lite/heavy models download on first use
            if complexity == 1:
                raise
            print(f"WARNING: could not load pose model {complexity} ({type(e).__name__}); "
                  "falling back to the bundled 'full' model (complexity 1).")
            complexity = 1
            pose = make(1)

        def infer(rgb, i):
            res = pose.process(rgb)
            return res.pose_landmarks.landmark if res.pose_landmarks else None
    else:
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        variant = {0: "lite", 1: "full", 2: "heavy"}[complexity]
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=_model_path(variant, model_dir)),
            running_mode=vision.RunningMode.VIDEO)
        pose = vision.PoseLandmarker.create_from_options(opts)

        def infer(rgb, i):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = pose.detect_for_video(img, int(i * 1000 / fps))
            return res.pose_landmarks[0] if res.pose_landmarks else None

    xy, vis = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lm = infer(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), i)
        if lm is None:
            xy.append(np.full((N_LANDMARKS, 2), np.nan, np.float32))
            vis.append(np.zeros(N_LANDMARKS, np.float32))
        else:
            xy.append(np.array([[p.x * w, p.y * h] for p in lm], np.float32))
            vis.append(np.array([getattr(p, "visibility", 1.0) for p in lm], np.float32))
        i += 1
        if progress and i % 25 == 0:
            progress(i)
    cap.release()
    pose.close()
    if not xy:
        raise ValueError(f"no frames read from {video}")
    return PoseSequence(np.stack(xy), np.stack(vis), float(fps), (w, h), os.path.basename(video),
                        {"backend": backend, "complexity": complexity})
