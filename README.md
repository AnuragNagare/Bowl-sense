# Bowl Sense

**Cricket bowling analysis from a single camera.** Give it a side-on phone video of a delivery and it
finds the key moments (back-foot contact, front-foot contact, release), measures the joint angles at
each, plots the bowling-hand speed, and lines two bowlers up side by side. Pose estimation is
MediaPipe; everything else is OpenCV, NumPy and SciPy. No GPU, no training, no sensors.

<!-- Add a demo GIF here once you have footage you own: ![demo](docs/demo.gif) -->

## Quick start

```bash
pip install -r requirements.txt

python analyse.py                      # asks for the path to your video
python analyse.py my_delivery.mp4      # or pass it directly
python analyse.py clip.mp4 --start 12 --end 19 --reference pro.mp4 --height-m 1.8

streamlit run app.py                   # same thing with a UI: upload a file or type its path
```

`analyse.py` works on whatever video you give it and picks the analysis itself:

| You give it | It runs | You get |
|---|---|---|
| A normal video (30+ frames, 15+ fps) | **Full analysis** | event timing, speed and angle curves, metrics, `dashboard.mp4` (your clip on the left; pose dots, live curves and stats on the right), optional side-by-side with a reference |
| A GIF or a few key frames | **Key-frame analysis** | pose and joint angles on each frame, played as smooth slow motion with live curves and six live stats. In-between values are interpolated and labelled as estimates on screen |

Missing paths, unreadable files and clips with no detectable bowler produce a plain-language error.

## Outputs (full analysis, in `out/`)

| File | Contents |
|---|---|
| `dashboard.mp4` | real clip (left) beside the pose view, live curves, event markers and key metrics (right) |
| `annotated.mp4` | the clip with skeleton, wrist trail and phase labels drawn on it |
| `comparison.mp4` | two deliveries side by side, time-aligned at back foot, front foot and release (needs `--reference`) |
| `curves.png` | wrist speed, elbow angle and front-knee angle against time from release |
| `metrics.json` | event times, metrics, pose-quality statistics, orientation warnings |

Videos are slowed to 30 fps, so a 120 fps clip plays in 4x slow motion. Use `--start` / `--end`
(seconds) to analyse a single delivery out of a longer clip.

## What it measures

- **Events:** back-foot contact (BFC), front-foot contact (FFC), release, and the phase between each
- **Angles at each event:** bowling elbow, front knee, trunk lean
- **Stride length and release height**, in body heights (or metres with `--height-m`)
- **Hand speed:** peak wrist speed relative to the shoulder
- **Comparison:** metric differences versus a reference delivery, with a feature distance after alignment

## How it works

1. **Pose** (`pose.py`): MediaPipe BlazePose on every frame. Its built-in smoothing is off, because it
   lags the arm exactly where it moves fastest. Missed detections stay empty.
2. **Clean** (`smooth.py`): drop low-visibility points, remove spikes, interpolate dropouts up to
   0.15 s (shape-preserving PCHIP), Savitzky-Golay smooth within continuous runs. The share of
   samples missing before and after cleaning is reported, so recovered data is never hidden.
3. **Orient** (`orient.py`): mirror the clip so the bowler runs left to right; the bowling arm is the
   wrist that rises highest above its shoulder. Warns if the camera is not side-on.
4. **Phases** (`phases.py`): the delivery is the fastest wrist-versus-shoulder sweep while the wrist
   is above the shoulder. Release is the wrist's highest point around it. A foot plant is a run of
   near-zero ankle speed; FFC is the last front-foot plant before release and BFC the last
   back-foot plant before FFC. Every fallback is flagged and lowers the reported confidence.
5. **Metrics** (`metrics.py`): angles and distances at those events. Lengths are in body heights so
   clips filmed from different distances compare.
6. **Compare** (`compare.py`): piecewise-linear time warp through BFC, FFC, release and
   follow-through end (exact at the events), or DTW on joint-angle features.

## Status: read this first

The full pipeline runs end to end and has **24 passing tests, but they use a synthetic bowler I
generated with known events** (`tests/synth.py`). They show the logic is self-consistent, handles
left- and right-arm bowlers, mirrored cameras, dropouts and spikes, and degrades sensibly at 30 fps.
They are **not** evidence of accuracy on real footage.

On real footage so far:

- Pose detection and joint angles have been run on four real key frames of one bowler (the
  key-frame analysis). Detection succeeded on all four.
- The event-timing logic has **not** yet been validated on real continuous video. Its thresholds
  (foot-plant speed, arm-height cut-off) are untuned.

To get honest numbers, label 20-30 real deliveries and run:

```bash
python tools/evaluate.py --labels data/labels.json --decimate 1,2,4
```

It reports event-timing error in milliseconds for BFC, FFC and release at the native frame rate
and, by decimating cached poses, at half and quarter frame rate (a 120 fps clip decimated by 4
behaves like a 30 fps phone clip). See `data/labels.example.json` for the label format. Tune on part
of the clips and report on the rest.

## Filming tips

Side-on, camera still on a tripod, the whole run-up and follow-through in frame, one bowler in shot,
60-120 fps slow motion if your phone has it. Broadcast footage usually will not work: it zooms, pans
and cuts between angles, so foot-contact and stride detection will fail or be low-confidence.

## Limits

- **2D only.** Angles are projections of a 3D movement. The elbow figure is indicative; it is not a
  legality test. Judging an action against the laws of cricket needs 3D motion capture.
- **Hand speed is not ball speed.** Ball speed needs radar or ball tracking.
- **Side-on, fixed camera, one bowler.** Shoulder-hip separation needs a behind or front view and is
  not computed. A panning camera breaks foot-plant detection.
- **Frame rate.** FFC to release is roughly 50-150 ms for fast bowlers, so a 30 fps clip gives only
  one to four frames between them. Low-fps results are flagged.
- **Motion blur.** Pose models jitter at release. Gaps up to 0.15 s are interpolated and the amount
  is stated in the pose-quality numbers.
- **Key-frame mode is estimated between frames.** Only the key frames are measured; the video marks
  the rest as INTERPOLATED.

## Requirements and MediaPipe versions

- Python 3.10+; `pip install -r requirements.txt`. `ffmpeg` is needed for `--start/--end` trimming and
  for H.264 output.
- **Newer MediaPipe (Tasks API):** the pose model is downloaded to `models/` on first run.
- **Older MediaPipe (0.10.14, Python <= 3.12):** the "full" model (complexity 1) is bundled; the lite
  and heavy models download on first use. If a download fails, the pipeline falls back to the bundled
  one with a warning.
- The key-frame tools use whichever API is installed.

## Footage and licences

Use your own clips, or clips shared with permission. Do not publish broadcast footage, or videos
rendered from it. MediaPipe is Apache-2.0. This repo is MIT.

## Project layout

```
analyse.py                  one entry point: give it any video path
app.py                      Streamlit demo (upload or type a path)
bowling_analyser/
  pose.py                   MediaPipe extraction (legacy and Tasks backends)
  smooth.py                 spike removal, gap filling, smoothing, quality stats
  orient.py                 left-to-right normalisation, bowling-arm detection
  phases.py                 BFC / FFC / release detection
  metrics.py                angles, stride, release height, speeds
  compare.py                event warp and DTW alignment, metric deltas
  render.py                 dashboard, annotated and comparison videos, curve plots
  pipeline.py, cli.py       orchestration and command line
tools/
  evaluate.py               score against hand labels, with frame-rate ablation
  keyframes_demo.py         pose + angles on a few key frames, real vs dots
  keyframes_smooth.py       key frames as smooth slow motion with live stats
tests/                      synthetic bowler and 24 tests
data/labels.example.json    label format for evaluation
```

## Roadmap

- [ ] Label 20-30 real deliveries and publish the timing-error table
- [ ] Tune thresholds on a training split, report on a held-out split
- [ ] Optional ball detection for release and ball speed
- [ ] Behind-the-arm view for shoulder-hip separation
- [ ] Batch mode and a CSV summary across many deliveries

## Run the tests

```bash
pytest -q
```
