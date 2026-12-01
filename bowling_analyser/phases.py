"""Detect the delivery events from a normalised (left-to-right) pose sequence.

Events, in order:
    start    first sustained run-up motion
    bfc      back-foot contact (last back-foot plant before front-foot contact)
    ffc      front-foot contact (the front foot lands and stays planted)
    release  bowling hand at its highest point over the shoulder, at the fast arm sweep
    end      end of follow-through

How each is found:
* The delivery is the fastest sweep of the bowling wrist *relative to the shoulder* while the
  wrist is above shoulder height. Run-up arm pumping is slower and stays below the shoulder.
* Release is the highest wrist position within a short window around that sweep peak.
* A foot "plant" is a run of frames where the ankle is nearly still in the (fixed) camera
  image. FFC is the last front-foot plant that starts before release.
* Every fallback is flagged in ``notes`` and lowers ``confidence``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .geometry import body_height, hip_centre, speed
from .landmarks import ARM
from .types import PoseSequence

PHASE_NAMES = ["run-up", "load", "delivery stride", "follow-through"]


@dataclass
class Phases:
    start: int
    bfc: int
    ffc: int
    release: int
    end: int
    fps: float
    confidence: str = "high"                 # high | medium | low
    notes: list = field(default_factory=list)

    def anchors(self):
        return [self.bfc, self.ffc, self.release, self.end]

    def phase_at(self, f: int) -> str:
        if f < self.bfc:
            return PHASE_NAMES[0]
        if f < self.ffc:
            return PHASE_NAMES[1]
        if f < self.release:
            return PHASE_NAMES[2]
        return PHASE_NAMES[3]

    def to_dict(self):
        d = asdict(self)
        d["times_s"] = {k: round(getattr(self, k) / self.fps, 3)
                        for k in ("start", "bfc", "ffc", "release", "end")}
        return d


def _runs(mask: np.ndarray, min_len: int):
    """Start index and length of each run of True values at least min_len long."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(s, e - s) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_len]


def detect_phases(seq: PoseSequence, info: dict, plant_bh_s: float = 0.6) -> Phases:
    xy, fps, T = seq.xy, seq.fps, len(seq)
    j = ARM[info["arm"]]
    H = body_height(xy, fallback=0.5 * seq.size[1])
    notes = []
    conf = 0  # count of fallbacks used

    # ---- delivery sweep: relative wrist speed while the wrist is above the shoulder -------
    rel = xy[:, j["wrist"]] - xy[:, j["shoulder"]]
    rel = _nanfill(rel)
    v_rel = speed(rel, fps) / H                                    # body heights / s
    above = (-rel[:, 1]) > 0.15 * H                                # image y grows downward
    cand = np.where(above, v_rel, -1.0)
    if cand.max() <= 0:
        raise ValueError("bowling wrist never rises above the shoulder: no delivery found")
    peak = int(np.argmax(cand))
    lo, hi = max(0, peak - int(0.15 * fps)), min(T, peak + int(0.10 * fps) + 1)
    release = lo + int(np.argmax(-rel[lo:hi, 1]))                  # highest point of the wrist

    # ---- foot plants ------------------------------------------------------------------
    front = _nanfill(xy[:, j["front_ankle"]])
    back = _nanfill(xy[:, j["back_ankle"]])
    sp_front = speed(front, fps) / H
    sp_back = speed(back, fps) / H
    min_plant = max(2, int(round(0.06 * fps)))
    window_back = int(0.7 * fps)

    ffc = None
    for s, n in reversed(_runs(sp_front < plant_bh_s, min_plant)):
        if s > release or release - s > int(0.6 * fps):
            continue
        if front[s, 0] >= back[s, 0] - 0.05 * H:                    # front foot ahead of back foot
            ffc = s
            break
    if ffc is None:
        ffc = max(0, release - int(0.12 * fps))
        notes.append("front-foot plant not found; FFC estimated from release time")
        conf += 2

    bfc = None
    for s, n in reversed(_runs(sp_back < plant_bh_s, min_plant)):
        if s < ffc - 1 and ffc - s <= window_back:
            bfc = s
            break
    if bfc is None:
        bfc = max(0, ffc - int(0.15 * fps))
        notes.append("back-foot plant not found; BFC estimated from FFC time")
        conf += 1

    # ---- run-up start and follow-through end -------------------------------------------
    hip = _nanfill(hip_centre(xy))
    v_hip = speed(hip, fps) / H
    moving = np.flatnonzero(v_hip[:bfc + 1] > 1.0)
    start = int(moving[0]) if len(moving) else 0
    end = min(T - 1, release + int(0.6 * fps))

    if release - ffc < 0:
        notes.append("release precedes FFC: event order is inconsistent")
        conf += 2
    if not (bfc < ffc <= release):
        ffc = int(np.clip(ffc, bfc + 1, max(bfc + 1, release)))
    if fps < 50:
        notes.append(f"{fps:.0f} fps: release and FFC can be off by a few frames "
                     "(use 60-120 fps slow-motion if you can)")
        conf += 1
    confidence = "high" if conf == 0 else "medium" if conf <= 1 else "low"
    return Phases(start=start, bfc=int(bfc), ffc=int(ffc), release=int(release), end=int(end),
                  fps=fps, confidence=confidence, notes=notes)


def _nanfill(a: np.ndarray) -> np.ndarray:
    """Fill NaN rows by interpolation, holding the ends. For event detection only."""
    a = a.copy()
    idx = np.arange(len(a))
    for c in range(a.shape[1]):
        ok = ~np.isnan(a[:, c])
        if ok.any():
            a[:, c] = np.interp(idx, idx[ok], a[ok, c])
    return a
