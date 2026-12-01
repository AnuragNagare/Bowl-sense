#!/usr/bin/env python3
"""Bowl Sense: analyse any bowling video you point it at.

    python analyse.py                       # asks for the path
    python analyse.py my_delivery.mp4       # or pass it directly
    python analyse.py clip.mp4 --start 12 --end 19 --reference pro.mp4 --height-m 1.8

It looks at the file and picks the right analysis:
  * a normal video (enough frames and frame rate)  -> full analysis: phases, speed and angle curves,
    metrics, and a dashboard video (your clip on the left, pose dots + live stats on the right)
  * a GIF or a handful of key frames               -> pose + joint angles on those frames, played back as
    smooth slow motion with live curves (in-between values are estimates and labelled as such)
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_FPS_FULL, MIN_FRAMES_FULL = 15.0, 30


def probe(path):
    """Return (n_frames, fps, width, height) for a video or GIF."""
    if path.lower().endswith(".gif"):
        from PIL import Image
        im = Image.open(path)
        n = getattr(im, "n_frames", 1)
        dur = []
        for i in range(n):
            im.seek(i)
            dur.append(im.info.get("duration", 100) or 100)
        return n, 1000.0 / (sum(dur) / len(dur)), im.size[0], im.size[1]
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("could not open it as a video (is the format supported? try mp4 or mov)")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, fps, w, h


def ask_path():
    while True:
        p = input("Path to your bowling video (mp4, mov, gif; drag the file here): ").strip().strip("'\"")
        if p:
            return os.path.expanduser(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="path to your video (asked for if omitted)")
    ap.add_argument("--out", default="out", help="folder for the results")
    ap.add_argument("--reference", help="second video to compare against (full analysis only)")
    ap.add_argument("--start", type=float, help="use only from this second (full analysis)")
    ap.add_argument("--end", type=float, help="use only up to this second (full analysis)")
    ap.add_argument("--height-m", type=float, help="bowler height in metres (adds metric units)")
    ap.add_argument("--labels", default="", help="key-frame mode: comma-separated caption per frame")
    ap.add_argument("--crop", default="", help="key-frame mode: x0,x1 crop around the bowler")
    ap.add_argument("--mode", choices=["auto", "full", "keyframes"], default="auto")
    args = ap.parse_args()

    path = os.path.expanduser(args.video) if args.video else ask_path()
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}\nCheck the path (in quotes if it has spaces).")
    try:
        n, fps, w, h = probe(path)
    except Exception as e:
        sys.exit(f"Cannot read {path}: {e}")
    print(f"{os.path.basename(path)}: {n} frames, {fps:.1f} fps, {w}x{h}")

    mode = args.mode
    if mode == "auto":
        mode = "full" if (n >= MIN_FRAMES_FULL and fps >= MIN_FPS_FULL) else "keyframes"
        why = ("enough frames for the full analysis" if mode == "full" else
               f"only {n} frames at {fps:.1f} fps: too sparse for timing, using the key-frame analysis")
        print(f"mode: {mode} ({why})")

    if mode == "full":
        cmd = [sys.executable, "-m", "bowling_analyser", "analyse", "--video", path, "--out", args.out]
        if args.reference:
            cmd += ["--reference", args.reference]
        if args.start is not None:
            cmd += ["--start", str(args.start)]
        if args.end is not None:
            cmd += ["--end", str(args.end)]
        if args.height_m:
            cmd += ["--height-m", str(args.height_m)]
        r = subprocess.run(cmd, cwd=HERE if not os.path.isabs(args.out) else None)
        if r.returncode:
            sys.exit("\nThe full analysis could not finish (see the error above). Common causes:\n"
                     "  - no person detected: make sure one bowler is clearly in frame\n"
                     "  - no delivery found: the clip must include the arm going over the top\n"
                     "  - not side-on or the camera pans/zooms: film side-on with a still camera\n"
                     "Tip: trim to a single delivery with --start and --end.")
        print(f"\nDone. Open {os.path.join(args.out, 'dashboard.mp4')} (real clip left, pose and stats right).")
    else:
        cmd = [sys.executable, os.path.join(HERE, "tools", "keyframes_smooth.py"), "--gif", path, "--out", args.out]
        if args.labels:
            cmd += ["--labels", args.labels]
        if args.crop:
            cmd += ["--crop", args.crop]
        r = subprocess.run(cmd)
        if r.returncode:
            sys.exit("\nThe key-frame analysis could not finish. If the bowler is small in the frame, pass "
                     "--crop x0,x1 (pixel columns around the bowler). A person must be visible in every frame.")
        print(f"\nDone. Open {os.path.join(args.out, 'keyframes_smooth.mp4')}.")


if __name__ == "__main__":
    main()
