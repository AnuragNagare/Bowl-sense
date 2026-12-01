"""Synthetic side-on bowler with known events, for testing the pipeline without footage.

A kinematic stick figure: hip travels at constant speed, feet alternate stance/swing with
minimum-jerk swings, the front foot lands at ``t_ffc`` and stays, and the bowling arm makes one
full forward rotation peaking at ``t_rel`` (wrist at the top at maximum speed). The generator
returns the exact ground-truth frames so detectors can be scored.
"""
from __future__ import annotations

import numpy as np

from bowling_analyser.landmarks import *          # noqa: F401,F403
from bowling_analyser.types import PoseSequence

W, HGT = 1280, 720
GROUND = 640.0
H = 400.0                                          # body height in pixels


def _mj(s):
    s = np.clip(s, 0, 1)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _foot(t, stances, lift=0.12 * H):
    """Foot x,y over time from stance intervals [(t0, t1, x)], minimum-jerk swings between."""
    x = np.zeros_like(t)
    y = np.full_like(t, GROUND)
    for i, tt in enumerate(t):
        if tt <= stances[0][0]:
            x[i] = stances[0][2]
            continue
        for k, (t0, t1, xs) in enumerate(stances):
            if t0 <= tt <= t1:
                x[i] = xs
                break
            if k + 1 < len(stances) and t1 < tt < stances[k + 1][0]:
                n0, _, xn = stances[k + 1]
                s = (tt - t1) / (n0 - t1)
                x[i] = xs + (xn - xs) * _mj(s)
                y[i] = GROUND - lift * np.sin(np.pi * s)
                break
        else:
            x[i] = stances[-1][2]
    return x, y


def _knee(hip, ank, angle_deg, side=1.0):
    """Knee position giving interior angle `angle_deg` at the knee (hip-knee-ankle)."""
    mid = (hip + ank) / 2
    d = ank - hip
    L = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    n = np.stack([d[:, 1], -d[:, 0]], axis=1) / L
    n = n * np.sign(n[:, :1] + 1e-9) * side            # perpendicular pointing +x
    off = (L / 2) / np.tan(np.radians(angle_deg)[:, None] / 2)
    return mid + n * off


def make_bowler(fps=120, arm="right", mirror=False, t_bfc=1.60, t_ffc=1.75, t_rel=1.88,
                total=3.0, v=520.0, noise=0.0, dropout=0.0, spikes=0, seed=0) -> tuple:
    rng = np.random.default_rng(seed)
    n = int(total * fps)
    t = np.arange(n) / fps
    x0 = 120.0
    tau = 0.15

    def hip_x(tt):
        tt = np.asarray(tt, float)
        run = x0 + v * np.minimum(tt, t_ffc)
        after = v * tau * (1 - np.exp(-np.maximum(tt - t_ffc, 0) / tau))
        return run + after

    # feet
    back = [(t_bfc - 0.68 * k, t_bfc - 0.68 * k + 0.2, float(hip_x(t_bfc - 0.68 * k + 0.1)) - 30)
            for k in range(3, 0, -1) if t_bfc - 0.68 * k > -0.2]
    back.append((t_bfc, t_bfc + 0.13, float(hip_x(t_bfc)) - 20))
    back.append((t_bfc + 0.5, total + 2, float(hip_x(t_bfc + 0.5)) + 40))
    front = [(t_bfc - 0.5 - 0.68 * k, t_bfc - 0.3 - 0.68 * k, float(hip_x(t_bfc - 0.4 - 0.68 * k)) + 20)
             for k in range(3, -1, -1) if t_bfc - 0.5 - 0.68 * k > -0.2]
    front.append((t_ffc, total + 2, float(hip_x(t_ffc)) + 250))
    bx, by = _foot(t, back)
    fx, fy = _foot(t, front)

    hx = hip_x(t)
    hip = np.stack([hx, np.full(n, GROUND - 0.5 * H)], 1)
    lean = np.interp(t, [0, t_ffc, t_rel, total], [8, 12, 22, 25])
    trunk_len = 0.30 * H
    sh = hip + trunk_len * np.stack([np.sin(np.radians(lean)), -np.cos(np.radians(lean))], 1)
    nose = sh + np.array([10.0, -0.13 * H])

    # bowling arm: one forward rotation about the shoulder, top of the arc at t_rel
    R = 0.35 * H
    u = (t - (t_rel - 0.4)) / 0.8
    sm = np.where(u <= 0, 0, np.where(u >= 1, 1, u * u * (3 - 2 * u)))
    alpha = np.radians(-180 + 360 * sm + np.where(u <= 0, 12 * np.sin(2 * np.pi * 1.5 * t), 0))
    wr = sh + R * np.stack([np.sin(alpha), -np.cos(alpha)], 1)
    elb_ang = 175 - 25 * np.clip((t_rel - t) / 0.1, 0, 1)
    arm_dir = wr - sh
    mid = (sh + wr) / 2
    nrm = np.stack([arm_dir[:, 1], -arm_dir[:, 0]], 1) / (np.linalg.norm(arm_dir, axis=1, keepdims=True) + 1e-9)
    el = mid + nrm * ((R / 2) / np.tan(np.radians(elb_ang)[:, None] / 2))

    # non-bowling arm: raised to ~horizontal near FFC then pulled down
    beta = np.radians(np.interp(t, [0, t_ffc - 0.3, t_ffc, t_rel + 0.15, total], [175, 175, 100, 130, 175]))
    wr2 = sh + 0.3 * H * np.stack([np.sin(beta), -np.cos(beta)], 1)
    el2 = (sh + wr2) / 2

    kn_front_ang = np.interp(t, [0, t_ffc, t_rel, total], [150, 150, 168, 170])
    hip_front = hip + np.array([0, 2.0])
    k_front = _knee(hip_front, np.stack([fx, fy], 1), kn_front_ang)
    k_back = _knee(hip, np.stack([bx, by], 1), np.full(n, 150.0))

    xy = np.zeros((n, 33, 2))
    xy[:] = nose[:, None, :]                          # unused landmarks sit on the head
    xy[:, NOSE] = nose
    right = arm == "right"
    sA, sB = (R_SHOULDER, L_SHOULDER) if right else (L_SHOULDER, R_SHOULDER)
    xy[:, sA], xy[:, sB] = sh, sh + np.array([-6.0, 0])
    eA, eB = (R_ELBOW, L_ELBOW) if right else (L_ELBOW, R_ELBOW)
    xy[:, eA], xy[:, eB] = el, el2
    wA, wB = (R_WRIST, L_WRIST) if right else (L_WRIST, R_WRIST)
    xy[:, wA], xy[:, wB] = wr, wr2
    # front leg is the leg opposite the bowling arm
    hF, kF, aF = (L_HIP, L_KNEE, L_ANKLE) if right else (R_HIP, R_KNEE, R_ANKLE)
    hB, kB, aB = (R_HIP, R_KNEE, R_ANKLE) if right else (L_HIP, L_KNEE, L_ANKLE)
    xy[:, hF], xy[:, hB] = hip_front, hip
    xy[:, kF], xy[:, kB] = k_front, k_back
    xy[:, aF], xy[:, aB] = np.stack([fx, fy], 1), np.stack([bx, by], 1)
    for heel, foot, a in ((L_HEEL, L_FOOT, L_ANKLE), (R_HEEL, R_FOOT, R_ANKLE)):
        xy[:, heel] = xy[:, a] + [-8, 6]
        xy[:, foot] = xy[:, a] + [18, 6]

    vis = np.ones((n, 33))
    if noise:
        xy = xy + rng.normal(0, noise, xy.shape)
    if dropout:
        # wrists drop out more often than the rest, as at real release
        for j in (R_WRIST, L_WRIST, R_ELBOW, L_ELBOW):
            bad = rng.random(n) < dropout
            xy[bad, j] = np.nan
            vis[bad, j] = 0
    for _ in range(spikes):
        f, j = rng.integers(10, n - 10), rng.choice([R_WRIST, L_WRIST, R_ANKLE, L_ANKLE])
        xy[f, j] += rng.choice([-1, 1], 2) * 0.5 * H

    if mirror:
        xy[..., 0] = W - xy[..., 0]
    truth = dict(bfc=int(round(t_bfc * fps)), ffc=int(round(t_ffc * fps)), release=int(round(t_rel * fps)))
    seq = PoseSequence(xy.astype(np.float32), vis.astype(np.float32), float(fps), (W, HGT), "synthetic")
    return seq, truth
