"""Biomechanical metrics at the detected events, from a normalised pose sequence.

All lengths are in body heights (BH) so clips filmed from different distances compare.
Angles come from a single 2D view, so they are projections. Elbow numbers in particular are
*indicative only*: a legality judgement needs 3D motion capture, and nothing here is one.
"""
from __future__ import annotations

import numpy as np

from .geometry import angle_deg, body_height, hip_centre, shoulder_centre, speed
from .landmarks import ARM
from .phases import Phases, _nanfill
from .types import PoseSequence


def _r(v, n=2):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def joint_angles(seq: PoseSequence, arm: str) -> dict:
    """Per-frame angle and position series used for metrics, plots and comparison."""
    xy = seq.xy
    j = ARM[arm]
    H = body_height(xy, fallback=0.5 * seq.size[1])
    sh, el, wr = xy[:, j["shoulder"]], xy[:, j["elbow"]], xy[:, j["wrist"]]
    fh, fk, fa = xy[:, j["front_hip"]], xy[:, j["front_knee"]], xy[:, j["front_ankle"]]
    trunk = shoulder_centre(xy) - hip_centre(xy)
    # +ve = leaning in the direction of travel (+x); image y points down so "up" is -y
    lean = np.degrees(np.arctan2(trunk[:, 0], -trunk[:, 1]))
    rel = wr - sh
    arm_ang = np.degrees(np.arctan2(rel[:, 0], -rel[:, 1]))       # 0 = vertically up, +ve = forward
    return dict(
        elbow=angle_deg(sh, el, wr),
        front_knee=angle_deg(fh, fk, fa),
        trunk_lean=lean,
        arm_angle=arm_ang,
        wrist_rel_speed=speed(_nanfill(rel), seq.fps) / H,
        wrist_speed=speed(_nanfill(wr), seq.fps) / H,
        wrist_height=(-(wr[:, 1] - sh[:, 1])) / H,
        H=H)


def compute_metrics(seq: PoseSequence, info: dict, ph: Phases, height_m: float | None = None) -> dict:
    j = ARM[info["arm"]]
    s = joint_angles(seq, info["arm"])
    xy, fps, H = seq.xy, seq.fps, s["H"]
    f, r = ph.ffc, ph.release

    def at(series, i):
        return _r(series[int(np.clip(i, 0, len(series) - 1))], 1)

    # moment the bowling arm passes horizontal on its way over the top, between FFC and release
    seg = s["wrist_height"][f:r + 1]
    horiz = f + int(np.argmax(seg >= 0)) if (len(seg) and (seg >= 0).any()) else f
    elbow_ext = s["elbow"][r] - s["elbow"][horiz] if horiz < r else float("nan")

    # front foot at FFC vs back foot where it landed (BFC): the back foot is already lifting at FFC
    stride = abs(xy[f, j["front_ankle"], 0] - xy[ph.bfc, j["back_ankle"], 0]) / H
    ground = np.nanmedian(xy[max(0, f - 2):f + 3, j["front_ankle"], 1])
    release_height = (ground - xy[r, j["wrist"], 1]) / H
    peak_rel = np.nanmax(s["wrist_rel_speed"][max(0, f - 2):min(len(seq), r + 4)])
    peak_abs = np.nanmax(s["wrist_speed"][max(0, f - 2):min(len(seq), r + 4)])

    m = dict(
        bowling_arm=info["arm"],
        timing=dict(
            run_up_to_bfc_s=_r((ph.bfc - ph.start) / fps, 3),
            bfc_to_ffc_s=_r((ph.ffc - ph.bfc) / fps, 3),
            ffc_to_release_s=_r((ph.release - ph.ffc) / fps, 3)),
        front_knee_angle_deg=dict(at_ffc=at(s["front_knee"], f), at_release=at(s["front_knee"], r),
                                  change=_r(s["front_knee"][r] - s["front_knee"][f], 1)),
        trunk_lean_deg=dict(at_ffc=at(s["trunk_lean"], f), at_release=at(s["trunk_lean"], r)),
        stride_length_bh=_r(stride),
        release_height_bh=_r(release_height),
        wrist_speed_peak_bh_s=dict(relative_to_shoulder=_r(peak_rel), absolute=_r(peak_abs)),
        elbow_indicative_2d=dict(at_release_deg=at(s["elbow"], r),
                                 at_arm_horizontal_deg=at(s["elbow"], horiz),
                                 extension_deg=_r(elbow_ext, 1),
                                 note="2D projection; not an ICC legality measurement"),
    )
    if height_m:
        m["wrist_speed_peak_m_s"] = _r(peak_abs * height_m)
        m["stride_length_m"] = _r(stride * height_m)
        m["wrist_speed_note"] = "hand speed, not ball speed"
    m["observations"] = observations(m)
    return m


def observations(m: dict) -> list:
    """Plain-language flags. Rules of thumb, not coaching verdicts."""
    out = []
    kn = m["front_knee_angle_deg"]
    if kn["at_ffc"] is not None and kn["at_release"] is not None:
        if kn["at_release"] >= 160:
            out.append("Front leg is close to straight at release (braced).")
        elif kn["change"] is not None and kn["change"] < -15:
            out.append("Front knee flexes by more than 15 degrees between FFC and release "
                       "(the leg is collapsing rather than bracing).")
    lean = m["trunk_lean_deg"]["at_release"]
    if lean is not None and lean < 0:
        out.append("Trunk is leaning back at release in this view.")
    ffr = m["timing"]["ffc_to_release_s"]
    if ffr is not None and ffr < 0.05:
        out.append("FFC to release is under 50 ms; at this frame rate the timing is uncertain.")
    return out
