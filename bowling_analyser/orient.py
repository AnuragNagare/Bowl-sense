"""Put every clip in a common frame: bowler runs left-to-right; find the bowling arm."""
from __future__ import annotations

import numpy as np

from .geometry import body_height, hip_centre
from .landmarks import ARM
from .types import PoseSequence


def normalise(seq: PoseSequence):
    """Mirror the clip (if needed) so the bowler travels towards +x, and detect the arm.

    Bowling arm = the wrist that gets highest above its shoulder at any point (the arm goes
    over the top at delivery; the other arm does not). Side-on camera is assumed: the
    ``side_on_score`` (run-up travel in body heights) warns when it is not.
    Returns (normalised_sequence, info).
    """
    xy = seq.xy
    H = body_height(xy, fallback=0.5 * seq.size[1])
    hip = hip_centre(xy)
    ok = ~np.isnan(hip[:, 0])
    if ok.sum() < 10:
        raise ValueError("too few frames with a detected body")
    xs = hip[ok, 0]
    k = max(3, len(xs) // 5)
    dx = float(np.median(xs[-k:]) - np.median(xs[:k]))
    direction = 1 if dx >= 0 else -1

    reach = {}
    for side, j in ARM.items():
        h = xy[:, j["shoulder"], 1] - xy[:, j["wrist"], 1]      # +ve when the wrist is above the shoulder
        reach[side] = float(np.nanmax(h)) if np.any(~np.isnan(h)) else -np.inf
    arm = "right" if reach["right"] >= reach["left"] else "left"
    margin = abs(reach["right"] - reach["left"]) / H

    out = seq.copy()
    mirrored = direction < 0
    if mirrored:
        out.xy[..., 0] = seq.size[0] - out.xy[..., 0]
    info = dict(arm=arm, mirrored=mirrored, direction=direction, body_height_px=H,
                side_on_score=round(abs(dx) / H, 2), arm_margin_bh=round(margin, 2),
                warnings=[])
    if info["side_on_score"] < 0.5:
        info["warnings"].append("little sideways travel: the camera may not be side-on, "
                                "so horizontal metrics (stride, trunk lean) are unreliable")
    if margin < 0.15:
        info["warnings"].append("bowling arm choice is low-confidence")
    return out, info
