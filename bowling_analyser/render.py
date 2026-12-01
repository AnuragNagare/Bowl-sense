"""Overlays, side-by-side comparison video and metric curve plots."""
from __future__ import annotations

import os
import shutil
import subprocess

import cv2
import numpy as np

from .compare import align
from .landmarks import ARM, SKELETON

PHASE_COLOURS = {"run-up": (180, 180, 180), "load": (0, 200, 255),
                 "delivery stride": (80, 200, 80), "follow-through": (255, 140, 60)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _load_frames(video: str, lo: int, hi: int, height: int, flip: bool):
    """Read frames [lo, hi] scaled to `height`. Returns (list_of_frames, scale)."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(lo, 0))
    frames, scale = [], 1.0
    for _ in range(lo, hi + 1):
        ok, fr = cap.read()
        if not ok:
            break
        scale = height / fr.shape[0]
        fr = cv2.resize(fr, (int(fr.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
        frames.append(cv2.flip(fr, 1) if flip else fr)
    cap.release()
    return frames, scale


def _draw_pose(img, pts, scale, arm, trail=None, thick=2):
    j = ARM[arm]
    bowl = {j["shoulder"], j["elbow"], j["wrist"]}
    P = pts * scale
    for a, b in SKELETON:
        if np.isnan(P[a]).any() or np.isnan(P[b]).any():
            continue
        col = (60, 60, 255) if (a in bowl and b in bowl) else (255, 220, 120)
        cv2.line(img, tuple(P[a].astype(int)), tuple(P[b].astype(int)), col, thick, cv2.LINE_AA)
    for k in (j["wrist"], j["front_ankle"], j["back_ankle"]):
        if not np.isnan(P[k]).any():
            cv2.circle(img, tuple(P[k].astype(int)), 5, (0, 255, 255), -1, cv2.LINE_AA)
    if trail is not None and len(trail) > 1:
        tr = (np.asarray(trail) * scale)
        for a, b in zip(tr[:-1], tr[1:]):
            if not (np.isnan(a).any() or np.isnan(b).any()):
                cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (60, 60, 255), 2, cv2.LINE_AA)


def _label(img, text, org, col=(255, 255, 255), size=0.7):
    cv2.putText(img, text, org, FONT, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, size, col, 2, cv2.LINE_AA)


def _panel(frame, an, f, scale, title, trail_len=14):
    img = frame.copy()
    f = int(np.clip(f, 0, len(an.norm) - 1))
    j = ARM[an.info["arm"]]
    trail = an.norm.xy[max(0, f - trail_len):f + 1, j["wrist"]]
    _draw_pose(img, an.norm.xy[f], scale, an.info["arm"], trail)
    ph = an.phases
    name = ph.phase_at(f)
    _label(img, title, (12, 28), (255, 255, 255), 0.8)
    _label(img, name.upper(), (12, 58), PHASE_COLOURS[name], 0.7)
    for ev, fr in (("BFC", ph.bfc), ("FFC", ph.ffc), ("RELEASE", ph.release)):
        if abs(f - fr) <= max(1, int(0.03 * an.raw.fps)):
            _label(img, ev, (12, 92), (0, 255, 255), 1.0)
    return img


def _timeline(width, an, f, h=14):
    bar = np.full((h, width, 3), 30, np.uint8)
    ph, T = an.phases, len(an.norm)
    lo, hi = ph.start, ph.end
    edges = [lo, ph.bfc, ph.ffc, ph.release, hi]
    for (a, b), name in zip(zip(edges[:-1], edges[1:]), PHASE_COLOURS):
        x0, x1 = int((a - lo) / max(hi - lo, 1) * width), int((b - lo) / max(hi - lo, 1) * width)
        cv2.rectangle(bar, (x0, 0), (x1, h), PHASE_COLOURS[name], -1)
    x = int(np.clip((f - lo) / max(hi - lo, 1), 0, 1) * (width - 1))
    cv2.line(bar, (x, 0), (x, h), (255, 255, 255), 2)
    return bar


def _encode(tmp: str, out: str):
    """Re-encode to H.264 when ffmpeg exists; otherwise keep the mp4v file."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out])
        if r.returncode == 0:
            os.remove(tmp)
            return out
    os.replace(tmp, out)
    return out


def annotated_video(video: str, an, out: str, height: int = 720, out_fps: float = 30.0,
                    pad_s: float = 0.4) -> str:
    ph = an.phases
    lo, hi = max(0, ph.start - int(pad_s * an.raw.fps)), min(len(an.norm) - 1, ph.end)
    frames, scale = _load_frames(video, lo, hi, height, an.info["mirrored"])
    if not frames:
        raise ValueError("could not read video frames")
    tmp = out + ".tmp.mp4"
    vw = None
    for k, fr in enumerate(frames):
        img = _panel(fr, an, lo + k, scale, "Delivery")
        img = np.vstack([img, _timeline(img.shape[1], an, lo + k)])
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                 (img.shape[1], img.shape[0]))
        vw.write(img)
    vw.release()
    return _encode(tmp, out)


def comparison_video(video_a: str, an_a, video_b: str, an_b, out: str, method: str = "events",
                     height: int = 540, out_fps: float = 30.0, pad_s: float = 0.3,
                     labels=("You", "Reference")) -> str:
    """Side by side, time-aligned so BFC, FFC and release coincide in both panels."""
    amap, sim = align(an_a.norm, an_a.info, an_a.phases, an_b.norm, an_b.info, an_b.phases, method)
    pa = an_a.phases
    lo = max(0, pa.start - int(pad_s * an_a.raw.fps))
    hi = min(len(an_a.norm) - 1, pa.end)
    a_frames, sa = _load_frames(video_a, lo, hi, height, an_a.info["mirrored"])
    idx_b = np.clip(np.round(amap(np.arange(lo, hi + 1))).astype(int), 0, len(an_b.norm) - 1)
    blo, bhi = int(idx_b.min()), int(idx_b.max())
    b_frames, sb = _load_frames(video_b, blo, bhi, height, an_b.info["mirrored"])
    tmp = out + ".tmp.mp4"
    vw = None
    for k, fa in enumerate(a_frames):
        fb_i = idx_b[k]
        if fb_i - blo >= len(b_frames):
            break
        pa_img = _panel(fa, an_a, lo + k, sa, labels[0])
        pb_img = _panel(b_frames[fb_i - blo], an_b, fb_i, sb, labels[1])
        w = pa_img.shape[1] + pb_img.shape[1]
        row = np.hstack([pa_img, pb_img])
        row = np.vstack([row, _timeline(w, an_a, lo + k)])
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (row.shape[1], row.shape[0]))
        vw.write(row)
    vw.release()
    return _encode(tmp, out)


def plot_curves(items, out: str):
    """Speed / elbow / knee curves versus time from release. items = [(label, Analysis), ...]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    spec = [("wrist_rel_speed", "Wrist speed rel. to shoulder (body heights/s)"),
            ("elbow", "Bowling elbow angle (deg, 2D)"),
            ("front_knee", "Front knee angle (deg, 2D)")]
    colours = ["#d62728", "#1f77b4", "#2ca02c"]
    for ax, (key, title) in zip(axes, spec):
        for c, (label, an) in zip(colours, items):
            ph, fps = an.phases, an.raw.fps
            f0, f1 = max(0, ph.bfc - int(0.3 * fps)), min(len(an.norm) - 1, ph.end)
            t = (np.arange(f0, f1 + 1) - ph.release) / fps
            ax.plot(t, an.series[key][f0:f1 + 1], color=c, lw=2, label=label)
            ax.axvline((ph.ffc - ph.release) / fps, color=c, ls=":", lw=1)
        ax.axvline(0, color="k", lw=1)
        ax.set_ylabel(title, fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("time from release (s)    solid black = release, dotted = front-foot contact")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------------------
# Dashboard video: source clip with skeleton on the left, live analysis panel on the right
# ---------------------------------------------------------------------------------------
def _draw_plot(img, box, t, y, title, cursor, events, colour, unit=""):
    """Progressively revealed line plot inside `box` = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), (45, 45, 45), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 90, 90), 1)
    _label(img, title, (x0 + 8, y0 + 20), (230, 230, 230), 0.5)
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return
    lo, hi = np.nanmin(y), np.nanmax(y)
    span = max(hi - lo, 1e-6)
    pad = 28
    px = lambda tt: int(x0 + 8 + (tt - t[0]) / (t[-1] - t[0]) * (x1 - x0 - 16))
    py = lambda v: int(y1 - 8 - (v - lo) / span * (y1 - y0 - pad - 8))
    for name, tt, col in events:
        cv2.line(img, (px(tt), y0 + pad - 4), (px(tt), y1 - 4), col, 1, cv2.LINE_AA)
    pts = [(px(a), py(b)) for a, b in zip(t, y) if not np.isnan(b)]
    for a, b, tt in zip(pts[:-1], pts[1:], t[ok][1:]):
        faint = tt > cursor
        cv2.line(img, a, b, tuple(int(c * 0.35) for c in colour) if faint else colour, 2, cv2.LINE_AA)
    cur = float(np.interp(cursor, t[ok], y[ok]))
    cv2.line(img, (px(cursor), y0 + pad - 4), (px(cursor), y1 - 4), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(img, (px(cursor), py(cur)), 4, (255, 255, 255), -1, cv2.LINE_AA)
    _label(img, f"{cur:.1f}{unit}", (x1 - 78, y0 + 20), colour, 0.55)


def _skeleton_view(an, f, lo, hi, width, height):
    """Dark canvas with the pose as dots and bones. Follows the bowler horizontally at a fixed
    scale, so arm and leg motion stay large and readable even through a long run-up."""
    img = np.full((height, width, 3), 18, np.uint8)
    xy = an.norm.xy
    j = ARM[an.info["arm"]]
    keys = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    seg = xy[lo:hi + 1][:, keys]
    y_top, y_bot = np.nanmin(seg[..., 1]), np.nanmax(seg[..., 1])
    scale = (height - 70) / max(y_bot - y_top, 1.0)
    oy = 48 - y_top * scale
    hipx = np.nanmean(xy[:, [23, 24], 0], axis=1)
    hipx = np.where(np.isnan(hipx), np.nanmean(hipx), hipx)
    cx = hipx[f]
    ox = width / 2 - cx * scale
    P = xy[f] * scale + [ox, oy]
    # ground line and moving ticks (they slide past, which shows how fast the bowler runs)
    gy = int(np.nanmax(xy[lo:hi + 1][:, [27, 28], 1]) * scale + oy + 6)
    cv2.line(img, (0, gy), (width, gy), (70, 70, 70), 1)
    step = max(1.0, an.info["body_height_px"] * 0.5) * scale
    k0 = int((-ox) // step)
    for k in range(k0, k0 + int(width // step) + 2):
        x = int(k * step + ox)
        cv2.line(img, (x, gy), (x, gy + 6), (70, 70, 70), 1)
    # trails: wrist path and hip path over the last ~0.3 s
    n = max(2, int(0.3 * an.raw.fps))
    for joint, col in ((j["wrist"], (60, 60, 255)), (j["front_ankle"], (120, 220, 120))):
        tr = xy[max(lo, f - n):f + 1, joint] * scale + [ox, oy]
        for q in range(len(tr) - 1):
            if not (np.isnan(tr[q]).any() or np.isnan(tr[q + 1]).any()):
                fade = (q + 1) / len(tr)
                cv2.line(img, tuple(tr[q].astype(int)), tuple(tr[q + 1].astype(int)),
                         tuple(int(c * fade) for c in col), 2, cv2.LINE_AA)
    bowl = {j["shoulder"], j["elbow"], j["wrist"]}
    for a, b in SKELETON:
        if np.isnan(P[a]).any() or np.isnan(P[b]).any():
            continue
        col = (70, 70, 255) if (a in bowl and b in bowl) else (230, 230, 230)
        cv2.line(img, tuple(P[a].astype(int)), tuple(P[b].astype(int)), col, 3, cv2.LINE_AA)
    for i in keys:
        if np.isnan(P[i]).any():
            continue
        hot = i in (j["wrist"], j["front_ankle"], j["back_ankle"])
        cv2.circle(img, tuple(P[i].astype(int)), 7 if hot else 5,
                   (0, 220, 255) if hot else (255, 190, 90), -1, cv2.LINE_AA)
    ph = an.phases
    name = ph.phase_at(f)
    _label(img, "POSE", (14, 28), (255, 255, 255), 0.75)
    _label(img, name.upper(), (100, 28), PHASE_COLOURS[name], 0.7)
    for ev, fr in (("BACK FOOT", ph.bfc), ("FRONT FOOT", ph.ffc), ("RELEASE", ph.release)):
        if abs(f - fr) <= max(1, int(0.03 * an.raw.fps)):
            _label(img, ev, (width // 2 - 70, height - 14), (0, 255, 255), 0.8)
    return img


def _analysis_panel(an, f, lo, hi, width, height):
    """Right-hand panel: dots-and-bones view on top, live curves and key metrics below."""
    ph, fps = an.phases, an.raw.fps
    sk_h = int(height * 0.43)
    top = _skeleton_view(an, f, lo, hi, width, sk_h)
    img = np.full((height, width, 3), 28, np.uint8)
    img[:sk_h] = top
    lo2 = max(lo, ph.bfc - int(0.8 * fps))          # plots start just before back-foot contact
    t = (np.arange(lo2, hi + 1) - ph.release) / fps
    cursor = max((f - ph.release) / fps, t[0])
    ev = [("BFC", (ph.bfc - ph.release) / fps, (0, 200, 255)),
          ("FFC", (ph.ffc - ph.release) / fps, (80, 220, 80)),
          ("REL", 0.0, (80, 80, 255))]
    s = an.series
    plots = [("Wrist speed rel. to shoulder (BH/s)", s["wrist_rel_speed"], (90, 90, 255), ""),
             ("Bowling elbow angle (2D)", s["elbow"], (255, 170, 80), "\u00b0"),
             ("Front knee angle (2D)", s["front_knee"], (120, 220, 120), "\u00b0")]
    ph_h, gap = 92, 6
    y0 = sk_h + 8
    for k, (title, series, col, unit) in enumerate(plots):
        b = (10, y0 + k * (ph_h + gap), width - 10, y0 + k * (ph_h + gap) + ph_h)
        _draw_plot(img, b, t, series[lo2:hi + 1], title, cursor, ev, col, unit)
    m = an.metrics
    y = y0 + 3 * (ph_h + gap) + 16
    lines = [f"Front knee  FFC {m['front_knee_angle_deg']['at_ffc']}\u00b0   release {m['front_knee_angle_deg']['at_release']}\u00b0"
             f"     Trunk lean  FFC {m['trunk_lean_deg']['at_ffc']}\u00b0   release {m['trunk_lean_deg']['at_release']}\u00b0",
             f"Stride {m['stride_length_bh']} BH     FFC to release {m['timing']['ffc_to_release_s']}s"
             f"     Peak wrist speed {m['wrist_speed_peak_bh_s']['relative_to_shoulder']} BH/s",
             f"Confidence: {ph.confidence}  |  2D view, indicative only (hand speed, not ball speed)"]
    for i, ln in enumerate(lines):
        if y + i * 20 < height - 4:
            _label(img, ln, (12, y + i * 20), (210, 210, 210), 0.45)
    return img


def dashboard_video(video: str, an, out: str, height: int = 720, panel_w: int = 720,
                    out_fps: float = 30.0, pad_s: float = 0.6, title: str = "",
                    overlay: bool = False) -> str:
    """Left: the real clip, untouched (run-up to follow-through), with a phase label.
    Right: the pose as dots and bones, live curves, event markers and key metrics.
    Set overlay=True to also draw the skeleton on the real clip."""
    ph = an.phases
    lo = max(0, ph.start - int(pad_s * an.raw.fps))
    hi = min(len(an.norm) - 1, ph.end)
    frames, scale = _load_frames(video, lo, hi, height, an.info["mirrored"])
    if not frames:
        raise ValueError("could not read video frames")
    tmp = out + ".tmp.mp4"
    vw = None
    for k, fr in enumerate(frames):
        f = lo + k
        if overlay:
            left = _panel(fr, an, f, scale, title or "Delivery")
        else:
            left = fr.copy()
            _label(left, title or "Delivery", (12, 28), (255, 255, 255), 0.8)
        right = _analysis_panel(an, f, lo, hi, panel_w, height)
        row = np.hstack([left, right])
        row = np.vstack([row, _timeline(row.shape[1], an, f)])
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (row.shape[1], row.shape[0]))
        vw.write(row)
    vw.release()
    return _encode(tmp, out)
