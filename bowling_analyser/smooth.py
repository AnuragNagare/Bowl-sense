"""Clean raw landmarks: drop low-confidence points and spikes, fill short gaps, smooth.

Fast arms at release are exactly where pose models jitter or drop out, so every step reports
how many joint-frames it touched. Those numbers go into the output so a reader can judge
how much of a result is measured and how much is recovered.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from .geometry import body_height
from .landmarks import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, R_ANKLE, R_ELBOW,
                        R_HIP, R_KNEE, R_SHOULDER, R_WRIST)
from .types import PoseSequence

KEY_JOINTS = [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP,
              L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]


def _fill_gaps(a: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolate NaN runs of length <= max_gap (shape-preserving PCHIP). Longer runs stay NaN."""
    out = a.copy()
    ok = ~np.isnan(a)
    if ok.sum() < 4:
        return out
    idx = np.arange(len(a))
    interp = PchipInterpolator(idx[ok], a[ok])
    nan_idx = np.where(~ok)[0]
    if len(nan_idx) == 0:
        return out
    # split NaN indices into runs
    runs = np.split(nan_idx, np.where(np.diff(nan_idx) > 1)[0] + 1)
    first, last = idx[ok][0], idx[ok][-1]
    for r in runs:
        if len(r) <= max_gap and r[0] > first and r[-1] < last:
            out[r] = interp(r)
    return out


def _smooth_runs(a: np.ndarray, window: int, order: int) -> np.ndarray:
    """Savitzky-Golay on each continuous non-NaN run (never smooths across a gap)."""
    out = a.copy()
    ok = ~np.isnan(a)
    if not ok.any():
        return out
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):
        n = e - s
        w = min(window, n if n % 2 else n - 1)
        if w >= order + 2:
            out[s:e] = savgol_filter(a[s:e], w, order)
    return out


def clean(seq: PoseSequence, vis_thr: float = 0.5, max_gap_s: float = 0.15,
          smooth_s: float = 0.10, spike_bh: float = 0.20):
    """Return (clean_sequence, stats).

    vis_thr:   landmarks below this visibility are treated as missing
    max_gap_s: longest dropout (seconds) that is interpolated
    smooth_s:  Savitzky-Golay window (seconds); short enough to keep the arm swing peak
    spike_bh:  a point further than this many body heights from its running median is a spike
    """
    out = seq.copy()
    xy = out.xy
    T = len(out)
    xy[out.vis < vis_thr] = np.nan
    H = body_height(xy, fallback=0.5 * out.size[1])
    before = np.isnan(xy[:, KEY_JOINTS, 0]).mean()

    # spikes: compare each point to a 5-frame median of itself
    for j in range(xy.shape[1]):
        for c in range(2):
            col = xy[:, j, c]
            if np.isnan(col).all():
                continue
            filled = np.where(np.isnan(col), np.nanmedian(col), col)
            med = median_filter(filled, size=5, mode="nearest")
            bad = np.abs(col - med) > spike_bh * H
            xy[bad, j, :] = np.nan
    after_spikes = np.isnan(xy[:, KEY_JOINTS, 0]).mean()

    max_gap = max(1, int(round(max_gap_s * out.fps)))
    window = max(5, int(round(smooth_s * out.fps)) | 1)
    # at low frame rates a 0.1 s window is only a few frames; keep the polynomial order low
    order = 3 if window >= 7 else 2
    for j in range(xy.shape[1]):
        for c in range(2):
            col = _fill_gaps(xy[:, j, c], max_gap)
            xy[:, j, c] = _smooth_runs(col, window, order)
    still_missing = np.isnan(xy[:, KEY_JOINTS, 0]).mean()

    stats = dict(frames=T, body_height_px=round(H, 1),
                 key_joint_missing_raw=round(float(before), 4),
                 key_joint_missing_after_spike_removal=round(float(after_spikes), 4),
                 key_joint_missing_final=round(float(still_missing), 4),
                 max_gap_frames=max_gap, smooth_window_frames=window)
    out.meta["clean"] = stats
    return out, stats
