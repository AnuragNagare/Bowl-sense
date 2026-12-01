"""Smooth slow-motion video from a few key frames, with a rich live statistics panel.

A short GIF (here 4 frames, ~1.7 fps) is too sparse to play smoothly. This tool:
  1. runs pose on each key frame (these are the only real measurements),
  2. holds each key frame briefly, then eases to the next (smoothstep) so playback is fluid,
  3. dissolves between real frames on the left (optical-flow warping was tried and ghosts badly
     when the subject moves this far between frames) and eases the skeleton on the right,
  4. renders live curves and statistics. The numbers are shape-preserving (PCHIP) interpolations of the
     angles measured on the key frames, so they cannot overshoot or invent a spike.

Everything between key frames is *estimated*. The video says so on screen: a green KEY FRAME tag
when a number is measured, a grey INTERPOLATED tag otherwise.

    python tools/keyframes_smooth.py --gif keyframes.gif --out out_smooth \
        --labels "RUN-UP,GATHER,ARM OVER THE TOP,FOLLOW-THROUGH" --crop 230,410
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from keyframes_demo import KEYS, detect, load_frames                  # noqa: E402
from bowling_analyser.geometry import angle_deg, body_height          # noqa: E402
from bowling_analyser.landmarks import (ARM, L_ANKLE, L_HIP, L_SHOULDER, R_ANKLE, R_HIP,   # noqa: E402
                                        R_SHOULDER, SKELETON)
from bowling_analyser.render import _label                            # noqa: E402

PANEL_W, FPS = 760, 30
COL = dict(elbow=(255, 170, 80), front=(120, 220, 120), back=(200, 140, 255), lean=(230, 230, 230),
           arm=(90, 90, 255), wrist=(0, 200, 255), ankle=(120, 200, 255))


# ------------------------------------------------------------------ interpolation
def interp_pose(XY, t):
    """PCHIP through the key-frame poses. XY (n,33,2) -> (len(t),33,2)."""
    n = len(XY)
    out = np.empty((len(t), 33, 2))
    for j in range(33):
        for c in range(2):
            out[:, j, c] = PchipInterpolator(np.arange(n), XY[:, j, c])(t)
    return out


# ------------------------------------------------------------------ statistics
def compute_series(P, arm, H):
    j = ARM[arm]
    el = angle_deg(P[:, j["shoulder"]], P[:, j["elbow"]], P[:, j["wrist"]])
    kf = angle_deg(P[:, j["front_hip"]], P[:, j["front_knee"]], P[:, j["front_ankle"]])
    back_hip = L_HIP if j["front_hip"] == R_HIP else R_HIP
    back_knee = 25 if back_hip == L_HIP else 26
    kb = angle_deg(P[:, back_hip], P[:, back_knee], P[:, j["back_ankle"]])
    tr = (P[:, L_SHOULDER] + P[:, R_SHOULDER]) / 2 - (P[:, L_HIP] + P[:, R_HIP]) / 2
    lean = np.degrees(np.arctan2(np.abs(tr[:, 0]), -tr[:, 1]))
    rel = P[:, j["wrist"]] - P[:, j["shoulder"]]
    arm_el = np.degrees(np.arctan2(np.abs(rel[:, 0]), -rel[:, 1]))          # 0 = straight up, 180 = down
    wh = -rel[:, 1] / H * 100
    asep = np.linalg.norm(P[:, L_ANKLE] - P[:, R_ANKLE], axis=1) / H * 100
    hip_h = (P[:, L_ANKLE, 1] + P[:, R_ANKLE, 1]) / 2 - (P[:, L_HIP, 1] + P[:, R_HIP, 1]) / 2
    return dict(elbow=el, front=kf, back=kb, lean=lean, arm=arm_el, wrist=wh, ankle=asep,
                hip=hip_h / H * 100)


def mini_plot(img, box, t, y, key_t, key_y, title, cursor, col, unit):
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), (42, 42, 42), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (85, 85, 85), 1)
    _label(img, title, (x0 + 8, y0 + 18), (225, 225, 225), 0.45)
    lo, hi = float(np.min(y)), float(np.max(y))
    span = max(hi - lo, 1e-6)
    px = lambda tt: int(x0 + 10 + (tt - t[0]) / (t[-1] - t[0]) * (x1 - x0 - 20))
    py = lambda v: int(y1 - 10 - (v - lo) / span * (y1 - y0 - 40))
    pts = [(px(a), py(b)) for a, b in zip(t, y)]
    for a, b, tt in zip(pts[:-1], pts[1:], t[1:]):
        c = tuple(int(v * 0.3) for v in col) if tt > cursor else col
        cv2.line(img, a, b, c, 2, cv2.LINE_AA)
    for kt, ky in zip(key_t, key_y):                       # measured values
        cv2.circle(img, (px(kt), py(ky)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (px(kt), py(ky)), 5, col, 1, cv2.LINE_AA)
    cur = float(np.interp(cursor, t, y))
    cv2.line(img, (px(cursor), y0 + 24), (px(cursor), y1 - 4), (255, 255, 255), 1, cv2.LINE_AA)
    _label(img, f"{cur:.0f}{unit}", (x1 - 62, y0 + 18), col, 0.5)


def big_stat(img, box, label, value, unit, col, measured):
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), (36, 36, 36), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (85, 85, 85), 1)
    cv2.putText(img, f"{value:.0f}", (x0 + 10, y0 + 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                col if measured else tuple(int(v * 0.6) for v in col), 3, cv2.LINE_AA)
    w = cv2.getTextSize(f"{value:.0f}", cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0][0]
    _label(img, unit, (x0 + 16 + w, y0 + 46), (170, 170, 170), 0.5)
    _label(img, label, (x0 + 10, y0 + 70), (215, 215, 215), 0.42)


# ------------------------------------------------------------------ rendering
def skeleton_view(P, XYk, x0, x1, h0, width, height, arm, trail, tag_key, name):
    j = ARM[arm]
    bowl = {j["shoulder"], j["elbow"], j["wrist"]}
    img = np.full((height, width, 3), 18, np.uint8)
    sc = (height - 20) / h0
    off = np.array([(width - (x1 - x0) * sc) / 2 - x0 * sc, 0.0])
    pts = P * sc + off
    for joint, col in ((j["wrist"], (60, 60, 255)), (j["front_ankle"], (120, 220, 120))):
        tr = trail[:, joint] * sc + off
        for q in range(len(tr) - 1):
            f = (q + 1) / len(tr)
            cv2.line(img, tuple(tr[q].astype(int)), tuple(tr[q + 1].astype(int)),
                     tuple(int(c * f) for c in col), 2, cv2.LINE_AA)
    for a, b in SKELETON:
        col = (70, 70, 255) if (a in bowl and b in bowl) else (230, 230, 230)
        cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), col, 3, cv2.LINE_AA)
    for k in KEYS:
        hot = k in (j["wrist"], j["front_ankle"], j["back_ankle"])
        cv2.circle(img, tuple(pts[k].astype(int)), 7 if hot else 5,
                   (0, 220, 255) if hot else (255, 190, 90), -1, cv2.LINE_AA)
    _label(img, "POSE", (14, 28), (255, 255, 255), 0.7)
    _label(img, name, (96, 28), (0, 220, 255), 0.65)
    tag, col = ("KEY FRAME  (measured)", (90, 220, 90)) if tag_key else ("INTERPOLATED  (estimated)", (150, 150, 150))
    _label(img, tag, (14, height - 14), col, 0.55)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", required=True)
    ap.add_argument("--out", default="out_smooth")
    ap.add_argument("--labels", default="")
    ap.add_argument("--crop", default="")
    ap.add_argument("--seconds-per-gap", type=float, default=1.8, help="slow-motion time between key frames")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    a = ap.parse_args()

    frames = load_frames(a.gif)
    n, (h0, w0) = len(frames), frames[0].shape[:2]
    x0, x1 = (int(v) for v in a.crop.split(",")) if a.crop else (0, w0)
    names = [s.strip().upper() for s in a.labels.split(",")] if a.labels else []
    names += [f"FRAME {i + 1}" for i in range(len(names), n)]
    XY = detect(frames, x0, x1, a.complexity)
    if np.isnan(XY).any():
        sys.exit("pose missing on a key frame; cannot interpolate")

    S = 2.0
    H, W = int(h0 * S), int((x1 - x0) * S)
    up = [cv2.resize(f[:, x0:x1], (W, H), interpolation=cv2.INTER_LANCZOS4) for f in frames]

    sub = int(a.seconds_per_gap * FPS)
    hold = 12
    ease = lambda x: x * x * (3 - 2 * x)

    def warp_u(u):
        """Hold on the key frame, ease across the middle 40% of the gap, hold on the next one."""
        return 0.0 if u <= 0.3 else 1.0 if u >= 0.7 else ease((u - 0.3) / 0.4)

    total = (n - 1) * sub + 1
    seg_of = [min(f // sub, n - 2) for f in range(total)]
    u_of = [(f - seg_of[f] * sub) / sub for f in range(total)]
    t = np.array([seg_of[f] + warp_u(u_of[f]) for f in range(total)])
    P = interp_pose(XY, t)
    reach = {s: np.nanmax(XY[:, d["shoulder"], 1] - XY[:, d["wrist"], 1]) for s, d in ARM.items()}
    arm = "right" if reach["right"] >= reach["left"] else "left"
    Hb = body_height(XY)
    key_ser = compute_series(XY, arm, Hb)                      # measured on the key frames only
    ser = {k: PchipInterpolator(np.arange(n), v)(t) for k, v in key_ser.items()}
    key_idx = [i * sub for i in range(n)]
    key_ser = {k: v for k, v in key_ser.items()}
    tt = np.arange(total, dtype=float)                           # curves are plotted against video time

    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_t.mp4")
    vw = None
    sk_h = 270
    for f in range(total):
        seg, u = seg_of[f], u_of[f]
        e = warp_u(u)
        real = up[seg] if e <= 0 else up[seg + 1] if e >= 1 else cv2.addWeighted(up[seg], 1 - e, up[seg + 1], e, 0)
        real = real.copy()
        near = seg if u < 0.5 else seg + 1
        is_key = e <= 0 or e >= 1
        label = names[near]
        _label(real, label, (10, 28), (255, 255, 255), 0.7)
        _label(real, "slow motion", (10, H - 12), (200, 200, 200), 0.5)

        panel = np.full((H, PANEL_W, 3), 28, np.uint8)
        trail = P[max(0, f - 14):f + 1]
        panel[:sk_h] = skeleton_view(P[f], XY, x0, x1, h0, PANEL_W, sk_h, arm, trail, is_key, label)
        # four live curves in a 2x2 grid
        gx, gy0, cw, ch, gap = 10, sk_h + 8, (PANEL_W - 30) // 2, 100, 8
        plots = [("elbow", "Bowling elbow angle", "°"), ("front", "Front knee angle", "°"),
                 ("lean", "Trunk lean from vertical", "°"), ("arm", "Bowling arm elevation (0=up)", "°")]
        for k, (key, title, unit) in enumerate(plots):
            bx = gx + (k % 2) * (cw + 10)
            by = gy0 + (k // 2) * (ch + gap)
            mini_plot(panel, (bx, by, bx + cw, by + ch), tt, ser[key], tt[key_idx], key_ser[key], title,
                      float(f), COL[key], unit)
        # six big live numbers
        sy = gy0 + 2 * (ch + gap) + 4
        cells = [("elbow", "Bowling elbow", "deg"), ("front", "Front knee", "deg"), ("back", "Back knee", "deg"),
                 ("lean", "Trunk lean", "deg"), ("wrist", "Wrist above shoulder", "% ht"),
                 ("ankle", "Ankle spread", "% ht")]
        bw, bh = (PANEL_W - 40) // 3, 74
        for k, (key, label_, unit) in enumerate(cells):
            bx = 10 + (k % 3) * (bw + 10)
            by = sy + (k // 3) * (bh + 8)
            big_stat(panel, (bx, by, bx + bw, by + bh), label_, float(ser[key][f]), unit, COL[key], is_key)
        _label(panel, "2D view from one camera: indicative, not a legality test. White dots = measured key frames.",
               (12, H - 12), (150, 150, 150), 0.4)

        row = np.hstack([real, panel])
        bar = np.full((12, row.shape[1], 3), 30, np.uint8)
        bar[:, :int(f / (total - 1) * row.shape[1])] = (0, 200, 255)
        for ki in key_idx:
            cv2.line(bar, (int(ki / (total - 1) * (row.shape[1] - 1)), 0), (int(ki / (total - 1) * (row.shape[1] - 1)), 12),
                     (255, 255, 255), 2)
        row = np.vstack([row, bar])
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (row.shape[1], row.shape[0]))
        reps = hold if f in (0, total - 1) else 1
        for _ in range(reps):
            vw.write(row)
        if f in (sub // 2, sub + sub // 2):
            cv2.imwrite(os.path.join(a.out, f"preview_{f}.png"), row)
    vw.release()
    out = os.path.join(a.out, "keyframes_smooth.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "19", "-movflags", "+faststart", out], check=True)
    os.remove(tmp)
    print("bowling arm:", arm, "| frames:", total, "| wrote", out)


if __name__ == "__main__":
    main()
