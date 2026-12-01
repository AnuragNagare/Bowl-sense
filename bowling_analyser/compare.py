"""Compare two deliveries: align them in time, then report metric differences.

Two alignments:
* ``events``: piecewise-linear time warp through BFC, FFC, release and end of follow-through.
  Robust, and exact at the events a coach cares about. Default.
* ``dtw``: dynamic time warping of a joint-angle feature sequence inside a Sakoe-Chiba band,
  anchored at the same events. Finer, but can over-warp when the signal is flat.
"""
from __future__ import annotations

import numpy as np

from .metrics import joint_angles
from .phases import Phases
from .types import PoseSequence


def event_map(a: Phases, b: Phases):
    """Return f(frames_in_A) -> frames_in_B (float) via piecewise-linear warp through the events."""
    xa = np.array([a.start, *a.anchors()], float)
    xb = np.array([b.start, *b.anchors()], float)
    # extend with unit slope outside the anchored range so every frame maps somewhere
    def f(frames):
        frames = np.asarray(frames, float)
        out = np.interp(frames, xa, xb)
        out = np.where(frames < xa[0], xb[0] + (frames - xa[0]), out)
        out = np.where(frames > xa[-1], xb[-1] + (frames - xa[-1]), out)
        return out
    return f


def _features(seq: PoseSequence, arm: str, lo: int, hi: int) -> np.ndarray:
    s = joint_angles(seq, arm)
    cols = [s["elbow"], s["front_knee"], s["trunk_lean"], s["arm_angle"], s["wrist_height"] * 100]
    F = np.stack(cols, axis=1)[lo:hi + 1]
    return F


def dtw_path(F1: np.ndarray, F2: np.ndarray, band: float = 0.25):
    """Classic DTW with a Sakoe-Chiba band (fraction of the longer length). Returns (path, cost)."""
    n, m = len(F1), len(F2)
    w = max(int(band * max(n, m)), abs(n - m) + 1)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        j0 = max(1, int(i * m / n) - w)
        j1 = min(m, int(i * m / n) + w)
        cost = np.linalg.norm(F2[j0 - 1:j1] - F1[i - 1], axis=1)
        for jj, j in enumerate(range(j0, j1 + 1)):
            D[i, j] = cost[jj] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return path[::-1], float(D[n, m] / len(path))


def align(seq_a, info_a, ph_a, seq_b, info_b, ph_b, method: str = "events"):
    """Return (map_a_to_b, similarity) where map_a_to_b(frames) gives float frames in B."""
    emap = event_map(ph_a, ph_b)
    lo_a, hi_a = ph_a.bfc, ph_a.end
    lo_b, hi_b = ph_b.bfc, ph_b.end
    Fa = _features(seq_a, info_a["arm"], lo_a, hi_a)
    Fb = _features(seq_b, info_b["arm"], lo_b, hi_b)
    sd = np.nanstd(np.vstack([Fa, Fb]), axis=0) + 1e-6
    Fa, Fb = np.nan_to_num(Fa / sd), np.nan_to_num(Fb / sd)
    # similarity: mean feature distance along the event-warped path (lower = more alike)
    idx_b = np.clip(np.round(emap(np.arange(lo_a, hi_a + 1)) - lo_b).astype(int), 0, len(Fb) - 1)
    sim_events = float(np.linalg.norm(Fa - Fb[idx_b], axis=1).mean())
    if method == "events":
        return emap, sim_events
    path, cost = dtw_path(Fa, Fb)
    pa = np.array([p[0] for p in path]) + lo_a
    pb = np.array([p[1] for p in path]) + lo_b
    # average duplicates so the map is a function
    ua, inv = np.unique(pa, return_inverse=True)
    mb = np.bincount(inv, weights=pb) / np.bincount(inv)

    def f(frames):
        frames = np.asarray(frames, float)
        out = np.interp(frames, ua, mb)
        out = np.where(frames < ua[0], emap(frames), out)
        return np.where(frames > ua[-1], emap(frames), out)
    return f, cost


def metric_deltas(ma: dict, mb: dict) -> list:
    """Flat table of A vs reference B for the headline metrics."""
    rows = []

    def add(name, a, b, unit=""):
        if a is None or b is None:
            return
        rows.append(dict(metric=name, you=a, reference=b, diff=round(a - b, 2), unit=unit))

    add("Front knee angle at FFC", ma["front_knee_angle_deg"]["at_ffc"], mb["front_knee_angle_deg"]["at_ffc"], "deg")
    add("Front knee angle at release", ma["front_knee_angle_deg"]["at_release"], mb["front_knee_angle_deg"]["at_release"], "deg")
    add("Trunk lean at FFC", ma["trunk_lean_deg"]["at_ffc"], mb["trunk_lean_deg"]["at_ffc"], "deg")
    add("Trunk lean at release", ma["trunk_lean_deg"]["at_release"], mb["trunk_lean_deg"]["at_release"], "deg")
    add("Stride length", ma["stride_length_bh"], mb["stride_length_bh"], "BH")
    add("Release height", ma["release_height_bh"], mb["release_height_bh"], "BH")
    add("Peak wrist speed (rel. to shoulder)", ma["wrist_speed_peak_bh_s"]["relative_to_shoulder"],
        mb["wrist_speed_peak_bh_s"]["relative_to_shoulder"], "BH/s")
    add("BFC to FFC", ma["timing"]["bfc_to_ffc_s"], mb["timing"]["bfc_to_ffc_s"], "s")
    add("FFC to release", ma["timing"]["ffc_to_release_s"], mb["timing"]["ffc_to_release_s"], "s")
    return rows
