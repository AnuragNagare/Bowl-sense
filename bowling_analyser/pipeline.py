"""End-to-end analysis of one clip."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from .metrics import compute_metrics, joint_angles
from .orient import normalise
from .phases import Phases, detect_phases
from .pose import extract_poses
from .smooth import clean
from .types import PoseSequence


@dataclass
class Analysis:
    video: str | None
    raw: PoseSequence          # as detected
    smooth: PoseSequence       # cleaned, original orientation
    norm: PoseSequence         # cleaned, bowler moving left-to-right
    info: dict
    phases: Phases
    metrics: dict
    quality: dict              # pose-cleaning statistics
    series: dict               # per-frame curves (elbow, knee, speed ...)

    def summary(self) -> dict:
        return dict(video=os.path.basename(self.video) if self.video else None,
                    fps=self.raw.fps, frames=len(self.raw), orientation=self.info,
                    phases=self.phases.to_dict(), metrics=self.metrics, pose_quality=self.quality)


def analyse_poses(seq: PoseSequence, video: str | None = None, height_m: float | None = None) -> Analysis:
    sm, quality = clean(seq)
    nm, info = normalise(sm)
    ph = detect_phases(nm, info)
    met = compute_metrics(nm, info, ph, height_m)
    return Analysis(video, seq, sm, nm, info, ph, met, quality, joint_angles(nm, info["arm"]))


def _cache_path(video: str, cache_dir: str, complexity: int) -> str:
    st = os.stat(video)
    key = hashlib.md5(f"{os.path.abspath(video)}|{st.st_size}|{st.st_mtime_ns}|{complexity}".encode()).hexdigest()[:12]
    return os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(video))[0]}_{key}.npz")


def analyse_video(video: str, cache_dir: str = ".cache", complexity: int = 2, height_m: float | None = None,
                  progress=None, backend: str = "auto") -> Analysis:
    """Pose results are cached on disk: re-analysis (new thresholds, new plots) is instant."""
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(video, cache_dir, complexity)
    if os.path.exists(path):
        seq = PoseSequence.load(path)
    else:
        seq = extract_poses(video, backend=backend, complexity=complexity, progress=progress)
        seq.save(path)
    return analyse_poses(seq, video, height_m)
