"""Command line: python -m bowling_analyser analyse --video clip.mp4 [--reference ref.mp4]"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess

from .compare import align, metric_deltas
from .pipeline import analyse_video
from .render import annotated_video, comparison_video, dashboard_video, plot_curves


def trim(video: str, start: float | None, end: float | None, out: str) -> str:
    """Cut [start, end] seconds into a new file (re-encoded so cuts are frame-accurate)."""
    if start is None and end is None:
        return video
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed for --start/--end")
    # -ss/-to after -i: slower than before -i, but frame-accurate
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video] + \
          (["-ss", str(start)] if start is not None else []) + \
          (["-to", str(end)] if end is not None else []) + \
          ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", out]
    subprocess.run(cmd, check=True)
    return out


def main(argv=None):
    try:
        _main(argv)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        raise SystemExit(f"\nError: {e}")


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="bowling_analyser")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyse", help="analyse a bowling clip")
    a.add_argument("--video", required=True)
    a.add_argument("--reference", help="a second clip to compare against")
    a.add_argument("--out", default="out")
    a.add_argument("--height-m", type=float, help="bowler height in metres (adds metric units)")
    a.add_argument("--complexity", type=int, default=2, choices=[0, 1, 2], help="pose model size")
    a.add_argument("--align", default="events", choices=["events", "dtw"])
    a.add_argument("--start", type=float, help="trim: start second (use only the delivery)")
    a.add_argument("--end", type=float, help="trim: end second")
    a.add_argument("--title", default="", help="label shown on the video panel")
    a.add_argument("--no-video", action="store_true", help="skip video rendering")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    prog = lambda n: print(f"  pose: {n} frames", flush=True)
    args.video = trim(args.video, args.start, args.end, os.path.join(args.out, "trimmed.mp4"))
    print("analysing", args.video)
    an = analyse_video(args.video, os.path.join(args.out, ".cache"), args.complexity, args.height_m, prog)
    result = an.summary()
    items = [("You", an)]
    if args.reference:
        print("analysing reference", args.reference)
        ref = analyse_video(args.reference, os.path.join(args.out, ".cache"), args.complexity, None, prog)
        _, sim = align(an.norm, an.info, an.phases, ref.norm, ref.info, ref.phases, args.align)
        result["reference"] = ref.summary()
        result["comparison"] = dict(alignment=args.align, feature_distance=round(sim, 3),
                                    deltas=metric_deltas(an.metrics, ref.metrics))
        items.append(("Reference", ref))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    plot_curves(items, os.path.join(args.out, "curves.png"))
    if not args.no_video:
        annotated_video(args.video, an, os.path.join(args.out, "annotated.mp4"))
        dashboard_video(args.video, an, os.path.join(args.out, "dashboard.mp4"), title=args.title)
        if args.reference:
            comparison_video(args.video, an, args.reference, ref, os.path.join(args.out, "comparison.mp4"),
                             method=args.align)
    print(json.dumps(an.metrics, indent=2))
    for w in an.info["warnings"] + an.phases.notes:
        print("WARNING:", w)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
