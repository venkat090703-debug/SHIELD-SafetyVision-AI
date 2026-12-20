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
    cols = st.columns(2 if len(running) > 1 else 1)
    for i, cid in enumerate(running):
        worker = svc.cameras.get(cid)
        status = worker.status()
        with cols[i % len(cols)]:
            jpeg = worker.latest_jpeg()
            if jpeg:
                st.image(jpeg, width="stretch")
            else:
                st.caption("Waiting for first frame …")
            st.caption(f"**{worker.camera.name}** · {status['fps']:.1f} fps "
                       f"· {status['frames']} frames · "
                       f"{status['events']} events"
                       + (f" · ⚠ {status['error']}" if status["error"]
                          else ""))
    feed = svc.alerts.dashboard.latest(6) if svc.alerts.dashboard else []
    if feed:
        st.markdown("**Latest alerts**")
        st.html("".join(C.alert_card(a) for a in feed))


def render() -> None:
    """Page body."""
    C.header("Camera Wall",
             "Every camera runs in its own thread and shares one model.")
    svc = C.services()
    cams = [c for c in svc.camera_configs() if c.enabled]
    if not cams:
        st.info("No enabled cameras - add them on Cameras & Zones.")
        return
    labels = {c.id: f"{c.name} ({c.id})" for c in cams}
    chosen = st.multiselect("Cameras", list(labels), default=list(labels),
                            format_func=labels.get)
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("▶ Start", type="primary", width="stretch"):
        try:
            C.detector()
        except ModelLoadError as exc:
            st.error(f"Model could not be loaded: {exc}")
            return
        for cam in cams:
            if cam.id in chosen and not svc.cameras.get(cam.id):
                try:
                    svc.cameras.start(cam)
                except SourceError as exc:
                    st.error(f"{cam.name}: {exc}")
    if c2.button("■ Stop all", width="stretch"):
        svc.cameras.stop_all()
    st.caption("CPU tip: each camera is processed at the speed the shared "
               "model allows; on a GPU or with a smaller frame size more "
               "cameras run in real time.")
    _wall(chosen)
