"""S.H.I.E.L.D. Sentinel - Streamlit dashboard (entry point).

S.H.I.E.L.D. = Safety Hazard Identification & Equipment Live Detection.

Run::

    streamlit run app.py

Pages live in ``dashboard/``; all the logic they call lives in the
``safetyvision`` package, so the same code also powers the FastAPI
service (``api/main.py``).
"""

from __future__ import annotations

import html

import streamlit as st

from dashboard import (
    about,
    analytics,
    cameras_page,
    common,
    history,
    home,
    image_check,
    live,
    system,
    wall,
)
from dashboard import theme as T

st.set_page_config(page_title=T.APP_NAME, page_icon="🛡️", layout="wide",
                   initial_sidebar_state="auto")
common.apply_style()

PAGES = {
    "home": st.Page(home.render, title="Command Center",
                    icon=":material/shield:", url_path="home",
                    default=True),
    "live": st.Page(live.render, title="Live Monitor",
                    icon=":material/radar:", url_path="live"),
    "wall": st.Page(wall.render, title="Camera Wall",
                    icon=":material/grid_view:", url_path="wall"),
    "image": st.Page(image_check.render, title="Image Scan",
                     icon=":material/center_focus_strong:",
                     url_path="image"),
    "violations": st.Page(history.render, title="Violations",
                          icon=":material/report:", url_path="violations"),
    "analytics": st.Page(analytics.render, title="Analytics",
                         icon=":material/insights:", url_path="analytics"),
    "cameras": st.Page(cameras_page.render, title="Cameras & Zones",
                       icon=":material/settings_input_antenna:",
                       url_path="cameras"),
    "system": st.Page(system.render, title="Model & System",
                      icon=":material/memory:", url_path="system"),
    "about": st.Page(about.render, title="About S.H.I.E.L.D.",
                     icon=":material/info:", url_path="about"),
}
common.PAGES = PAGES

page = st.navigation({
    "": [PAGES["home"]],
    "Monitor": [PAGES["live"], PAGES["wall"], PAGES["image"]],
    "Review": [PAGES["violations"], PAGES["analytics"]],
    "Configure": [PAGES["cameras"], PAGES["system"]],
    "Info": [PAGES["about"]],
})

with st.sidebar:
    emblem = T.icon("home", "#ffd000")
    st.html("<div class='sv-brand'><div class='emb' style=\"background-image:"
            f"url('{emblem}')\"></div><div><div class='n'>"
            f"{html.escape(T.APP_SHORT)}</div><div class='x'>SENTINEL · "
            "AI SAFETY GRID</div></div></div>")
    try:
        svc = common.services()
        stats = svc.db.stats()
        running = len(svc.cameras.workers)
        rows = [("STATUS", "<span class='sv-dot'></span>ONLINE"),
                ("EVENTS · 7D", stats["total"]),
                ("OPEN", stats["open"]),
                ("CAMS LIVE", running),
                ("MODEL", svc.settings.ppe_model_path.stem)]
        st.html("<div class='sv-telemetry'>" + "".join(
            f"<div class='row'><span>{k}</span><b>{v}</b></div>"
            for k, v in rows) + "</div>")
    except Exception as exc:   # keep the UI usable if the DB is down
        st.error(f"Database problem: {exc}")

page.run()
