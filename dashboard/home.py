"""Command Center: the home page - only big buttons into each module."""

from __future__ import annotations

import html

import streamlit as st

from dashboard import common as C
from dashboard import theme as T

# (page key, title, one-line description) in a symmetric 4 x 2 grid.
MODULES = [
    ("live", "Live Monitor",
     "Scan one camera, video or webcam in real time."),
    ("wall", "Camera Wall",
     "Every site camera at once, one shared AI core."),
    ("image", "Image Scan",
     "Drop a photo or snap one: instant PPE check."),
    ("violations", "Violations",
     "Audit trail with snapshots, review and export."),
    ("analytics", "Analytics",
     "Hot-spots, trends and peak hours at a glance."),
    ("cameras", "Cameras & Zones",
     "Register feeds and draw restricted zones."),
    ("system", "Model & System",
     "Accuracy, training curves and the policy."),
    ("about", "About",
     "What SHIELD is and how it works."),
]


def _card(key: str, title: str, desc: str, index: int) -> None:
    t = T.THEMES[key]
    st.html(f"<style>.st-key-card_{key} {{--c:{t.accent};}}</style>")
    with st.container(key=f"card_{key}"):
        st.html(
            f"<div class='hc-top'><span class='no'>{index:02d}</span>"
            f"<span>{html.escape(t.tag)}</span></div>"
            f"<div class='hc-icon' style=\"background-image:url('"
            f"{T.icon(key, t.accent)}')\"></div>"
            f"<div class='hc-title'>{html.escape(title)}</div>"
            f"<div class='hc-desc'>{html.escape(desc)}</div>")
        st.page_link(C.PAGES[key], label="ENTER  ▸", width="stretch")


def render() -> None:
    """Page body."""
    st.session_state["_accent"] = T.THEMES["home"].accent
    st.session_state["_accent2"] = T.THEMES["home"].accent2
    st.html(T.page_css("home"))
    emblem = T.icon("home", "#0b0b0b")
    st.html(
        "<div class='sv-hazard'></div>"
        "<div class='sv-hero'>"
        f"<div class='emb' style=\"background-image:url('{emblem}')\">"
        "</div>"
        "<div class='sys'>// AI safety grid · online "
        "<span class='sv-blink'>▮</span></div>"
        f"<div class='name'>{html.escape(T.APP_SHORT)}</div>"
        "<div class='sub'>SAFETYVISION AI</div>"
        f"<div class='exp'>{html.escape(T.APP_EXPANSION)}</div>"
        f"<div class='tag'>{html.escape(T.APP_TAGLINE)}</div>"
        "</div>")
    with st.container(key="homegrid"):
        for row in (MODULES[:4], MODULES[4:]):
            cols = st.columns(4, gap="medium")
            for col, (key, title, desc) in zip(cols, row):
                with col:
                    _card(key, title, desc,
                          [m[0] for m in MODULES].index(key) + 1)
    st.html("<div class='sv-hazard'></div>"
            "<div class='sv-foot'>YOLOv8 · OpenCV · FastAPI · Streamlit"
            "</div>")
