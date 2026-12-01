"""Streamlit demo: upload a bowling clip (and optionally a reference) and get the analysis.

    streamlit run app.py
"""
import os
import tempfile

import pandas as pd
import streamlit as st

from bowling_analyser.compare import align, metric_deltas
from bowling_analyser.pipeline import analyse_video
from bowling_analyser.render import annotated_video, comparison_video, plot_curves

st.set_page_config(page_title="Cricket Bowling Analyser", layout="wide")
st.title("Cricket Bowling Analyser")
st.caption("Pose-based phase detection, metrics and comparison from a single side-on camera. "
           "Indicative only: 2D angles are projections, and nothing here is an ICC legality test.")

with st.sidebar:
    height_m = st.number_input("Bowler height (m, optional)", 0.0, 2.5, 0.0, 0.01)
    complexity = st.selectbox("Pose model", [1, 2, 0], format_func=lambda v: {0: "lite", 1: "full", 2: "heavy (best)"}[v])
    method = st.radio("Time alignment", ["events", "dtw"], help="events: exact at BFC/FFC/release. dtw: finer but can over-warp.")
    st.markdown("**Filming tips**: side-on, camera still, whole run-up and follow-through in frame, "
                "60-120 fps slow-motion if possible, one bowler in shot.")

c1, c2 = st.columns(2)
up_a = c1.file_uploader("Your delivery", type=["mp4", "mov", "m4v"])
path_a = c1.text_input("...or the path to a video on this computer", placeholder="C:/videos/my_delivery.mp4")
up_b = c2.file_uploader("Reference delivery (optional)", type=["mp4", "mov", "m4v"])
path_b = c2.text_input("...or a path to the reference video", placeholder="")


def _save(up, folder):
    path = os.path.join(folder, up.name)
    with open(path, "wb") as f:
        f.write(up.getbuffer())
    return path


def _resolve(up, typed, folder):
    """An uploaded file wins; otherwise a typed path that exists. Returns a path or None."""
    if up is not None:
        return _save(up, folder)
    typed = typed.strip().strip("'\"")
    if typed:
        typed = os.path.expanduser(typed)
        if not os.path.isfile(typed):
            raise FileNotFoundError(f"File not found: {typed}")
        return typed
    return None


if (up_a or path_a.strip()) and st.button("Analyse", type="primary"):
    work = tempfile.mkdtemp()
    cache = os.path.join(work, "cache")
    try:
        with st.spinner("Estimating pose (this is the slow part)..."):
            va = _resolve(up_a, path_a, work)
            if va.lower().endswith(".gif"):
                raise ValueError("GIFs are too sparse for this analysis. Run `python analyse.py your.gif` "
                                 "for the key-frame version.")
            an = analyse_video(va, cache, complexity, height_m or None)
            ref = vb = None
            vb = _resolve(up_b, path_b, work)
            if vb:
                ref = analyse_video(vb, cache, complexity)
        for w in an.info["warnings"] + an.phases.notes:
            st.warning(w)
        st.subheader("Detected events")
        d = an.phases.to_dict()["times_s"]
        st.write(f"Confidence: **{an.phases.confidence}**   |   "
                 + "   ".join(f"{k.upper()}: {v:.2f}s" for k, v in d.items()))
        q = an.quality
        st.caption(f"Pose quality: {q['key_joint_missing_raw']*100:.1f}% of key-joint samples missing raw, "
                   f"{q['key_joint_missing_final']*100:.1f}% after gap-filling.")
        with st.spinner("Rendering..."):
            items = [("You", an)] + ([("Reference", ref)] if ref else [])
            png = plot_curves(items, os.path.join(work, "curves.png"))
            ann = annotated_video(va, an, os.path.join(work, "annotated.mp4"))
            cmp_path = None
            if ref:
                cmp_path = comparison_video(va, an, vb, ref, os.path.join(work, "comparison.mp4"), method=method)
        left, right = st.columns(2)
        left.video(cmp_path or ann)
        right.image(png)
        st.subheader("Metrics")
        if ref:
            _, sim = align(an.norm, an.info, an.phases, ref.norm, ref.info, ref.phases, method)
            st.dataframe(pd.DataFrame(metric_deltas(an.metrics, ref.metrics)), hide_index=True)
            st.caption(f"Feature distance after alignment: {sim:.2f} (lower = more alike).")
        st.json(an.metrics, expanded=False)
        for o in an.metrics["observations"]:
            st.info(o)
    except Exception as e:                       # show a readable failure rather than a stack trace
        st.error(f"Could not analyse this clip: {e}")
