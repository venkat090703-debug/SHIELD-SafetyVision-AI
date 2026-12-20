"""SafetyVision AI - Streamlit dashboard (entry point).

Run::

    streamlit run app.py

Pages live in ``dashboard/``; all the logic they call lives in the
``safetyvision`` package, so the same code also powers the FastAPI
service (``api/main.py``).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard import (
    analytics,
    cameras_page,
    common,
    history,
    image_check,
    live,
    system,
    wall,
)

STATIC = Path(__file__).resolve().parent / "static"

st.set_page_config(page_title="SafetyVision AI", page_icon="🦺",
                   layout="wide")
common.apply_style()

PAGES = [
    st.Page(live.render, title="Live Monitor", icon=":material/videocam:",
            url_path="live", default=True),
    st.Page(wall.render, title="Camera Wall",
            icon=":material/grid_view:", url_path="wall"),
    st.Page(image_check.render, title="Image Check",
            icon=":material/image_search:", url_path="image"),
    st.Page(history.render, title="Violations",
            icon=":material/report:", url_path="violations"),
    st.Page(analytics.render, title="Analytics",
            icon=":material/insights:", url_path="analytics"),
    st.Page(cameras_page.render, title="Cameras & Zones",
            icon=":material/settings_input_antenna:", url_path="cameras"),
    st.Page(system.render, title="Model & System",
            icon=":material/memory:", url_path="system"),
]

st.logo(str(STATIC / "logo.png"), size="large",
        icon_image=str(STATIC / "icon.png"))

page = st.navigation(PAGES)

with st.sidebar:
    try:
        svc = common.services()
        stats = svc.db.stats()
        st.metric("Violations (7 days)", stats["total"])
        st.metric("Open (not reviewed)", stats["open"])
        running = len(svc.cameras.workers)
        st.caption(f"Cameras running: {running} · "
                   f"Alerts: {', '.join(svc.alerts.channel_names)}")
    except Exception as exc:   # keep the UI usable if the DB is down
        st.error(f"Database problem: {exc}")

page.run()
