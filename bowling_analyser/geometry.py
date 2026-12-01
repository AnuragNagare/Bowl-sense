"""Small geometry helpers shared across modules."""
from __future__ import annotations

import numpy as np

from .landmarks import L_ANKLE, L_HIP, L_SHOULDER, NOSE, R_ANKLE, R_HIP, R_SHOULDER


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b (degrees) for points a-b-c. Works on (..., 2) arrays; 180 = straight."""
    v1, v2 = a - b, c - b
    cosv = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1, 1)))


def mid(xy: np.ndarray, i: int, j: int) -> np.ndarray:
    return (xy[:, i] + xy[:, j]) / 2


def body_height(xy: np.ndarray, fallback: float = 500.0) -> float:
    """Pixel height proxy: 90th percentile of nose-to-mid-ankle distance (standing frames)."""
    d = np.linalg.norm(xy[:, NOSE] - mid(xy, L_ANKLE, R_ANKLE), axis=1)
    d = d[~np.isnan(d)]
    # the head is above the nose a little; scale up so units are roughly full body heights
    return float(np.percentile(d, 90) * 1.07) if len(d) else fallback


def speed(p: np.ndarray, fps: float) -> np.ndarray:
    """Speed (units/s) of a (T, 2) trajectory by central differences."""
    return np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps


def hip_centre(xy: np.ndarray) -> np.ndarray:
    return mid(xy, L_HIP, R_HIP)


def shoulder_centre(xy: np.ndarray) -> np.ndarray:
    return mid(xy, L_SHOULDER, R_SHOULDER)
