"""Camera Wall: several cameras processed in background threads."""

from __future__ import annotations

import streamlit as st

from dashboard import common as C
from safetyvision.detection.detector import ModelLoadError
from safetyvision.video.ingest import SourceError


@st.fragment(run_every=1.0)
def _wall(camera_ids: list[str]) -> None:
    """Auto-refreshing grid of the newest annotated frames."""
    svc = C.services()
    running = [cid for cid in camera_ids if svc.cameras.get(cid)]
    if not running:
        st.info("No camera running. Select cameras and press **Start**.")
        return
    per_row = 2 if len(running) > 1 else 1
    for start in range(0, len(running), per_row):
        cols = st.columns(per_row, gap="medium")
        for col, cid in zip(cols, running[start:start + per_row]):
            worker = svc.cameras.get(cid)
            status = worker.status()
            with col:
                with C.panel(f"cam_{cid}"):
                    C.panel_title(f"{worker.camera.name} · {cid}")
                    jpeg = worker.latest_jpeg()
                    if jpeg:
                        st.image(jpeg, width="stretch")
                    else:
                        st.html("<div class='sv-note'>Waiting for the first "
                                "frame ...</div>")
                    st.caption(f"{status['fps']:.1f} FPS · "
                               f"{status['frames']} frames · "
                               f"{status['events']} events"
                               + (f" · ⚠ {status['error']}"
                                  if status["error"] else ""))
                    if status["frames"] and status["fps"] < 0.5:
                        st.html("<div class='sv-slow'>⏳ Slower than usual: "
                                "the CPU is shared by several cameras."
                                "</div>")
    feed = svc.alerts.dashboard.latest(6) if svc.alerts.dashboard else []
    if feed:
        with C.panel("wall_alerts"):
            C.panel_title("Latest alerts")
            st.html("".join(C.alert_card(a) for a in feed))


def render() -> None:
    """Page body."""
    C.header("Camera Wall",
             "Every camera runs in its own thread and shares one model.",
             "wall")
    svc = C.services()
    cams = [c for c in svc.camera_configs() if c.enabled]
    if not cams:
        st.info("No enabled cameras - add them on Cameras & Zones.")
        return
    labels = {c.id: f"{c.name} ({c.id})" for c in cams}
    with C.panel("wall_ctl"):
        C.panel_title("Camera grid")
        chosen = st.multiselect("Cameras", list(labels),
                                default=list(labels),
                                format_func=labels.get)
        c1, c2 = st.columns(2)
        start = c1.button("▶ Start all", type="primary", width="stretch")
        stop = c2.button("■ Stop all", width="stretch")
        st.caption("Each camera is processed as fast as the shared model "
                   "allows; a GPU or smaller frames run more cameras in "
                   "real time.")
    if start:
        try:
            C.run_with_notice(lambda: svc.detector,
                              "Loading the AI models ...")
        except ModelLoadError as exc:
            st.error(f"Model could not be loaded: {exc}")
            return
        for cam in cams:
            if cam.id in chosen and not svc.cameras.get(cam.id):
                try:
                    svc.cameras.start(cam)
                except SourceError as exc:
                    st.error(f"{cam.name}: {exc}")
    if stop:
        svc.cameras.stop_all()
    _wall(chosen)
