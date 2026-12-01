"""Pose + joint angles on a few key frames (a short GIF or a handful of images).

Use this when you only have a sequence of still key frames, which is too sparse for the full
timing analysis (that needs 30+ fps). Output: a montage PNG (real frames on top, pose dots
below, angles at the bottom) and a side-by-side MP4 that holds each frame for 1.5 s.

    python tools/keyframes_demo.py --gif keyframes.gif --out out_keyframes \
        --labels "RUN-UP,GATHER,ARM OVER THE TOP,FOLLOW-THROUGH" --crop 230,410

--crop x0,x1 crops each frame horizontally to the bowler (useful for a vertical strip inside a
wider frame); omit it to use the full frame.
"""
import argparse
import os
import subprocess
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bowling_analyser.geometry import angle_deg                      # noqa: E402
from bowling_analyser.landmarks import (ARM, L_ANKLE, L_HIP, L_SHOULDER, L_WRIST, NOSE,   # noqa: E402
                                        R_HIP, R_SHOULDER, R_WRIST, SKELETON)
from bowling_analyser.render import _label                            # noqa: E402

KEYS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]


def load_frames(path):
    im = Image.open(path)
    out = []
    for i in range(getattr(im, "n_frames", 1)):
        im.seek(i)
        out.append(cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR))
    return out


def _make_detector(complexity):
    """Return fn(rgb) -> landmark list or None. Legacy API if present, else the Tasks API."""
    if hasattr(mp, "solutions"):
        pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=complexity,
                                      min_detection_confidence=0.3)
        return lambda rgb: (lambda r: r.pose_landmarks.landmark if r.pose_landmarks else None)(pose.process(rgb))
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    from bowling_analyser.pose import _model_path
    variant = {0: "lite", 1: "full", 2: "heavy"}[complexity]
    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=_model_path(variant, "models")),
        running_mode=vision.RunningMode.IMAGE, min_pose_detection_confidence=0.3)
    lm = vision.PoseLandmarker.create_from_options(opts)

    def run(rgb):
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return res.pose_landmarks[0] if res.pose_landmarks else None
    return run


def detect(frames, x0, x1, complexity=1, upscale=3):
    """Pose on each (cropped, upscaled) frame. Returns (n, 33, 2) pixels in full-frame coordinates."""
    infer = _make_detector(complexity)
    xy = np.full((len(frames), 33, 2), np.nan)
    for i, fr in enumerate(frames):
        crop = fr[:, x0:x1]
        up = cv2.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        lm = infer(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))
        if lm is not None:
            xy[i] = [[p.x * up.shape[1] / upscale + x0, p.y * up.shape[0] / upscale] for p in lm]
        else:
            print(f"frame {i}: no person detected")
    return xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", required=True, help="animated GIF (or single image) of key frames")
    ap.add_argument("--out", default="out_keyframes")
    ap.add_argument("--labels", default="", help="comma-separated caption per frame")
    ap.add_argument("--crop", default="", help="x0,x1 horizontal crop around the bowler")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    args = ap.parse_args()

    frames = load_frames(args.gif)
    h0, w0 = frames[0].shape[:2]
    x0, x1 = (int(v) for v in args.crop.split(",")) if args.crop else (0, w0)
    names = [s.strip().upper() for s in args.labels.split(",")] if args.labels else []
    names += [f"FRAME {i + 1}" for i in range(len(names), len(frames))]
    XY = detect(frames, x0, x1, args.complexity)

    reach = {s: np.nanmax(XY[:, d["shoulder"], 1] - XY[:, d["wrist"], 1]) for s, d in ARM.items()}
    arm = "right" if reach["right"] >= reach["left"] else "left"
    j = ARM[arm]
    bowl = {j["shoulder"], j["elbow"], j["wrist"]}
    S = 2.0
    H, W = int(h0 * S), int((x1 - x0) * S)

    def angles(xy):
        el = angle_deg(xy[j["shoulder"]], xy[j["elbow"]], xy[j["wrist"]])
        kn = angle_deg(xy[j["front_hip"]], xy[j["front_knee"]], xy[j["front_ankle"]])
        t = (xy[L_SHOULDER] + xy[R_SHOULDER]) / 2 - (xy[L_HIP] + xy[R_HIP]) / 2
        lean = abs(np.degrees(np.arctan2(t[0], -t[1])))
        wr = (xy[j["shoulder"], 1] - xy[j["wrist"], 1]) / (xy[L_ANKLE, 1] - xy[NOSE, 1] + 1e-6)
        return el, kn, lean, wr * 100

    def real_panel(i):
        return cv2.resize(frames[i][:, x0:x1], (W, H), interpolation=cv2.INTER_CUBIC)

    def dots_panel(i, h=None):
        h = h or H
        sc = h / h0
        img = np.full((h, W, 3), 18, np.uint8)
        pts = (XY[i] - [x0, 0]) * sc + [(W - (x1 - x0) * sc) / 2, 0]
        for a, b in SKELETON:
            if np.isnan(pts[a]).any() or np.isnan(pts[b]).any():
                continue
            col = (70, 70, 255) if (a in bowl and b in bowl) else (230, 230, 230)
            cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), col, 3, cv2.LINE_AA)
        for k in KEYS:
            if np.isnan(pts[k]).any():
                continue
            hot = k in (j["wrist"], j["front_ankle"], j["back_ankle"])
            cv2.circle(img, tuple(pts[k].astype(int)), 7 if hot else 5,
                       (0, 220, 255) if hot else (255, 190, 90), -1, cv2.LINE_AA)
        return img

    def info(i, h=150):
        el, kn, lean, wr = angles(XY[i])
        b = np.full((h, W, 3), 28, np.uint8)
        _label(b, names[i], (10, 26), (0, 220, 255), 0.6)
        _label(b, f"Bowling elbow  {el:.0f} deg", (10, 60), (255, 170, 80), 0.5)
        _label(b, f"Front knee     {kn:.0f} deg", (10, 86), (120, 220, 120), 0.5)
        _label(b, f"Trunk lean     {lean:.0f} deg", (10, 112), (210, 210, 210), 0.5)
        _label(b, f"Wrist above shoulder {wr:+.0f}% body ht", (10, 138), (90, 90, 255), 0.42)
        return b

    os.makedirs(args.out, exist_ok=True)
    n = len(frames)
    cols = [np.vstack([real_panel(i), dots_panel(i), info(i)]) for i in range(n)]
    gap = np.full((cols[0].shape[0], 8, 3), 40, np.uint8)
    parts = []
    for k, c in enumerate(cols):
        parts += [c] + ([gap] if k < n - 1 else [])
    cv2.imwrite(os.path.join(args.out, "keyframes_montage.png"), np.hstack(parts))

    tmp = os.path.join(args.out, "_t.mp4")
    vw = None
    for i in range(n):
        row = np.hstack([real_panel(i), np.vstack([dots_panel(i, H - 150), info(i)])])
        bar = np.full((12, row.shape[1], 3), 30, np.uint8)
        bar[:, int(i / n * row.shape[1]):int((i + 1) / n * row.shape[1])] = (0, 200, 255)
        row = np.vstack([row, bar])
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 30, (row.shape[1], row.shape[0]))
        for _ in range(45):
            vw.write(row)
    vw.release()
    out = os.path.join(args.out, "keyframes_sidebyside.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", out], check=True)
    os.remove(tmp)
    print("bowling arm:", arm)
    for i in range(n):
        print(names[i], [round(float(v), 1) for v in angles(XY[i])])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
