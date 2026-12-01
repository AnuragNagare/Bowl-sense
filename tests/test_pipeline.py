import os

import cv2
import numpy as np
import pytest

from bowling_analyser.compare import align, dtw_path, event_map, metric_deltas
from bowling_analyser.landmarks import R_WRIST
from bowling_analyser.pipeline import analyse_poses
from bowling_analyser.render import annotated_video, comparison_video, plot_curves
from bowling_analyser.smooth import _fill_gaps
from synth import H, W, HGT, make_bowler

TOL_S = 0.04          # event error budget on clean synthetic data


def _err_s(an, truth):
    return {k: abs(getattr(an.phases, k) - truth[k]) / an.raw.fps for k in truth}


@pytest.mark.parametrize("fps", [120, 60, 30])
@pytest.mark.parametrize("kw", [dict(), dict(arm="left", mirror=True), dict(mirror=True),
                                dict(noise=1.5, dropout=0.08, spikes=3)])
def test_events_found_within_tolerance(fps, kw):
    seq, truth = make_bowler(fps=fps, **kw)
    an = analyse_poses(seq)
    tol = max(TOL_S, 1.5 / fps) * (1.5 if kw.get("noise") else 1)
    for k, e in _err_s(an, truth).items():
        assert e <= tol, f"{k} off by {e:.3f}s at {fps} fps {kw}"


def test_arm_and_orientation():
    an = analyse_poses(make_bowler(arm="left", mirror=True)[0])
    assert an.info["arm"] == "left" and an.info["mirrored"] is True
    an = analyse_poses(make_bowler(arm="right")[0])
    assert an.info["arm"] == "right" and an.info["mirrored"] is False
    assert an.info["side_on_score"] > 1.0


def test_metrics_match_generator_truth():
    an = analyse_poses(make_bowler(fps=120)[0])
    m = an.metrics
    assert abs(m["front_knee_angle_deg"]["at_ffc"] - 150) < 3
    assert abs(m["front_knee_angle_deg"]["at_release"] - 167.5) < 4
    assert abs(m["trunk_lean_deg"]["at_ffc"] - 12) < 3
    assert abs(m["elbow_indicative_2d"]["extension_deg"] - 25) < 6
    assert abs(m["stride_length_bh"] - 0.87) < 0.06
    assert abs(m["timing"]["ffc_to_release_s"] - 0.13) < 0.03
    assert m["wrist_speed_peak_bh_s"]["relative_to_shoulder"] > 3.5


def test_left_arm_metrics_equal_right_arm_metrics():
    r = analyse_poses(make_bowler(arm="right")[0]).metrics
    l = analyse_poses(make_bowler(arm="left", mirror=True)[0]).metrics
    assert abs(r["front_knee_angle_deg"]["at_ffc"] - l["front_knee_angle_deg"]["at_ffc"]) < 2
    assert abs(r["stride_length_bh"] - l["stride_length_bh"]) < 0.05


def test_cleaning_recovers_dropouts_and_reports_it():
    seq, _ = make_bowler(noise=1.0, dropout=0.08, spikes=4)
    an = analyse_poses(seq)
    q = an.quality
    assert q["key_joint_missing_raw"] > 0
    assert q["key_joint_missing_final"] < q["key_joint_missing_raw"]


def test_fill_gaps_short_filled_long_left():
    a = np.arange(40, dtype=float)
    a[5:8] = np.nan           # short gap
    a[20:30] = np.nan         # long gap
    out = _fill_gaps(a, max_gap=4)
    assert not np.isnan(out[5:8]).any() and np.allclose(out[5:8], [5, 6, 7], atol=0.2)
    assert np.isnan(out[20:30]).all()


def test_low_fps_is_flagged():
    an = analyse_poses(make_bowler(fps=30)[0])
    assert an.phases.confidence in ("medium", "low")
    assert any("fps" in n for n in an.phases.notes)


def test_decimation_matches_native_low_fps_roughly():
    seq, truth = make_bowler(fps=120)
    an = analyse_poses(seq.decimate(4))
    assert an.raw.fps == 30 and an.raw.meta["decimated_by"] == 4
    assert abs(an.phases.release / 30 - truth["release"] / 120) < 0.06


def test_no_delivery_raises():
    seq, _ = make_bowler()
    seq.xy[:, 12] = seq.xy[:, 24] + [0, 80]     # arms never rise
    seq.xy[:, 16] = seq.xy[:, 24] + [0, 80]
    seq.xy[:, 11] = seq.xy[:, 23] + [0, 80]
    seq.xy[:, 15] = seq.xy[:, 23] + [0, 80]
    with pytest.raises(ValueError):
        analyse_poses(seq)


def test_event_map_hits_anchors_and_dtw_self_similarity():
    a = analyse_poses(make_bowler(fps=120)[0])
    b = analyse_poses(make_bowler(fps=120, t_bfc=1.50, t_ffc=1.70, t_rel=1.86, total=3.2)[0])
    f = event_map(a.phases, b.phases)
    for fa, fb in zip(a.phases.anchors(), b.phases.anchors()):
        assert abs(f(fa) - fb) < 1e-6
    _, sim_self = align(a.norm, a.info, a.phases, a.norm, a.info, a.phases, "events")
    assert sim_self < 1e-6
    fd, cost = align(a.norm, a.info, a.phases, b.norm, b.info, b.phases, "dtw")
    assert np.isfinite(cost) and np.all(np.diff(fd(np.arange(a.phases.bfc, a.phases.end))) >= -1e-6)
    assert metric_deltas(a.metrics, b.metrics)


def test_dtw_path_is_monotonic():
    x = np.sin(np.linspace(0, 6, 80))[:, None]
    y = np.sin(np.linspace(0, 6, 60) ** 1.05)[:, None]
    path, cost = dtw_path(x, y)
    assert path[0] == (0, 0) and path[-1] == (79, 59)
    assert all(b[0] >= a[0] and b[1] >= a[1] for a, b in zip(path, path[1:]))


def _write_video(seq, path):
    """Draw a crude stick figure so the renderer has real frames to read."""
    from bowling_analyser.landmarks import SKELETON
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), seq.fps, (W, HGT))
    for f in range(len(seq)):
        img = np.full((HGT, W, 3), 90, np.uint8)
        for a, b in SKELETON:
            cv2.line(img, tuple(seq.xy[f, a].astype(int)), tuple(seq.xy[f, b].astype(int)), (255, 255, 255), 3)
        vw.write(img)
    vw.release()


def test_render_smoke(tmp_path):
    seq_a, _ = make_bowler(fps=60, arm="left", mirror=True)
    seq_b, _ = make_bowler(fps=60, t_bfc=1.5, t_ffc=1.68, t_rel=1.84, total=3.0)
    va, vb = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    _write_video(seq_a, va)
    _write_video(seq_b, vb)
    a, b = analyse_poses(seq_a, va), analyse_poses(seq_b, vb)
    out1 = annotated_video(va, a, str(tmp_path / "ann.mp4"), height=240)
    out2 = comparison_video(va, a, vb, b, str(tmp_path / "cmp.mp4"), height=240)
    png = plot_curves([("You", a), ("Ref", b)], str(tmp_path / "c.png"))
    for p in (out1, out2, png):
        assert os.path.getsize(p) > 2000
    cap = cv2.VideoCapture(out2)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) > 30
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) > 400


def test_dashboard_video(tmp_path):
    from bowling_analyser.render import dashboard_video
    seq, _ = make_bowler(fps=60)
    v = str(tmp_path / "a.mp4")
    _write_video(seq, v)
    an = analyse_poses(seq, v)
    out = dashboard_video(v, an, str(tmp_path / "dash.mp4"), height=360, panel_w=480)
    cap = cv2.VideoCapture(out)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) > 30
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) > 600
