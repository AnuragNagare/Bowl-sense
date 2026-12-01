"""Score event detection against hand-labelled frames, with a frame-rate ablation.

labels.json maps each clip to the frame numbers (at the clip's NATIVE frame rate) you labelled:

    {"clips/asha_01.mp4": {"bfc": 212, "ffc": 231, "release": 244}, ...}

For each clip the pose is extracted once (cached). To see how accuracy depends on the camera's
frame rate, the cached pose is then decimated (every 2nd, 4th frame ...) and the detectors are
rerun: a 120 fps clip decimated by 4 behaves like a 30 fps phone clip.

    python tools/evaluate.py --labels data/labels.json --decimate 1,2,4
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bowling_analyser.pipeline import analyse_poses, _cache_path          # noqa: E402
from bowling_analyser.pose import extract_poses                           # noqa: E402
from bowling_analyser.types import PoseSequence                           # noqa: E402

EVENTS = ("bfc", "ffc", "release")


def load_pose(video, cache_dir, complexity):
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(video, cache_dir, complexity)
    if os.path.exists(path):
        return PoseSequence.load(path)
    seq = extract_poses(video, complexity=complexity)
    seq.save(path)
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--root", default=".", help="folder the label paths are relative to")
    ap.add_argument("--cache-dir", default=".cache")
    ap.add_argument("--complexity", type=int, default=2)
    ap.add_argument("--decimate", default="1,2,4")
    ap.add_argument("--out", default="evaluation.json")
    args = ap.parse_args()
    labels = json.load(open(args.labels))
    factors = [int(x) for x in args.decimate.split(",")]

    rows = {n: {e: [] for e in EVENTS} for n in factors}
    failures = {n: 0 for n in factors}
    for clip, lab in labels.items():
        seq = load_pose(os.path.join(args.root, clip), args.cache_dir, args.complexity)
        for n in factors:
            try:
                an = analyse_poses(seq.decimate(n) if n > 1 else seq)
            except ValueError:
                failures[n] += 1
                continue
            for e in EVENTS:
                if e in lab:
                    pred_native = getattr(an.phases, e) * n
                    rows[n][e].append(abs(pred_native - lab[e]) / seq.fps * 1000)

    report = {}
    print(f"{'fps':>6} {'event':>8} {'n':>3} {'mean ms':>9} {'median':>8} {'p90':>7} {'worst':>7}")
    for n in factors:
        fps = seq.fps / n
        for e in EVENTS:
            v = np.array(rows[n][e])
            if len(v):
                report[f"{fps:.0f}fps_{e}"] = dict(n=len(v), mean_ms=v.mean(), median_ms=float(np.median(v)),
                                                  p90_ms=float(np.percentile(v, 90)), worst_ms=v.max())
                print(f"{fps:6.0f} {e:>8} {len(v):3d} {v.mean():9.1f} {np.median(v):8.1f} "
                      f"{np.percentile(v, 90):7.1f} {v.max():7.1f}")
        if failures[n]:
            print(f"{fps:6.0f} detection failures: {failures[n]} of {len(labels)} clips")
    json.dump(report, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
