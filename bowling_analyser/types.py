"""Core data container: a sequence of 2D poses with timing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landmarks import N_LANDMARKS


@dataclass
class PoseSequence:
    xy: np.ndarray                 # (T, 33, 2) pixels, NaN where unknown
    vis: np.ndarray                # (T, 33) landmark visibility 0..1
    fps: float
    size: tuple                    # (width, height) of the source frames
    source: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.xy.ndim == 3 and self.xy.shape[1:] == (N_LANDMARKS, 2)
        assert self.vis.shape == self.xy.shape[:2]

    def __len__(self):
        return self.xy.shape[0]

    def copy(self) -> "PoseSequence":
        return PoseSequence(self.xy.copy(), self.vis.copy(), self.fps, self.size,
                            self.source, dict(self.meta))

    def decimate(self, n: int) -> "PoseSequence":
        """Keep every n-th frame: emulates a camera running at fps / n (frame-rate ablation)."""
        out = PoseSequence(self.xy[::n].copy(), self.vis[::n].copy(), self.fps / n,
                           self.size, self.source, dict(self.meta))
        out.meta["decimated_by"] = n * self.meta.get("decimated_by", 1)
        return out

    def save(self, path: str):
        np.savez_compressed(path, xy=self.xy, vis=self.vis, fps=self.fps,
                            size=np.array(self.size), source=self.source)

    @classmethod
    def load(cls, path: str) -> "PoseSequence":
        d = np.load(path, allow_pickle=False)
        return cls(d["xy"], d["vis"], float(d["fps"]), tuple(int(v) for v in d["size"]),
                   str(d["source"]))
