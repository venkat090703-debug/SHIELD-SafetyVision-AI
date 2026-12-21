"""Shared helpers for the Streamlit pages: services, styling, widgets."""

from __future__ import annotations

import concurrent.futures as cf
import html
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import theme as T
from safetyvision.config import PROJECT_ROOT
from safetyvision.rules.policy import TITLES

# Chart / UI colours on the dark page panels.
SURFACE = "#0d1016"
PAGE = "#07080b"
INK = "#eef2f7"
INK_2 = "#a3adbb"
GRID = "rgba(255,255,255,0.07)"
AXIS = "rgba(255,255,255,0.18)"
SERIES_1 = "#338ced"          # fallback; pages use their own accent
# Operations that normally finish faster than this (seconds) get a
# "taking longer than usual" notice when they overrun.
SLOW_AFTER_S = 5.0
# st.Page objects by key, set by app.py (used by the home buttons).
PAGES: dict = {}
# Status palette for severity - always shown with a text label too.
SEVERITY_COLOR = {"low": "#338ced", "medium": "#fbb315",
                  "high": "#f18a59", "critical": "#dc3c3d"}
SEVERITY_ICON = {"low": "●", "medium": "▲", "high": "◆", "critical": "■"}
SEQ_BLUE = ["#191919", "#0e3d7e", "#1757ac", "#2370cd", "#338ced",
            "#6aabf1", "#9dc8f7"]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"


@st.cache_resource(show_spinner="Starting services ...")
def services():
    """One ``Services`` per Streamlit server process."""
    from safetyvision.services import get_services
    return get_services()


@st.cache_resource(show_spinner="Loading detection models ...")
def detector():
    """Load models once (first use)."""
    return services().detector


def apply_style() -> None:
    """Inject the shared CSS (fonts come from .streamlit/config.toml)."""
    st.html(T.GLOBAL_CSS)


def accent() -> str:
    """Accent colour of the page being rendered."""
    return st.session_state.get("_accent", T.THEMES["home"].accent)


def accent2() -> str:
    """Second accent colour of the page being rendered."""
    return st.session_state.get("_accent2", T.THEMES["home"].accent2)


def header(title: str, subtitle: str = "", theme: str = "home") -> None:
    """Themed HUD page header; also sets the page colours."""
    t = T.THEMES[theme]
    st.session_state["_accent"] = t.accent
    st.session_state["_accent2"] = t.accent2
    st.html(T.page_css(theme))
    icon = T.icon(theme, t.accent)
    st.html(
        "<div class='sv-head'>"
        f"<div class='sv-code'>// {t.code} · {html.escape(t.tag)} "
        "<span class='sv-blink'>▮</span></div>"
        f"<div class='sv-title'><span class='ic' style=\"background-image:"
        f"url('{icon}')\"></span>{html.escape(title)}</div>"
        + (f"<div class='sv-sub'>{html.escape(subtitle)}</div>"
           if subtitle else "")
        + "<div class='sv-bar'></div></div>")


def panel(name: str):
    """A HUD panel (styled keyed container)."""
    return st.container(key=f"panel_{name}")


def panel_title(text: str) -> None:
    """Small uppercase panel heading."""
    st.html(f"<div class='sv-ptitle'>{html.escape(text)}</div>")


def run_with_notice(fn, label: str, slow_after: float = SLOW_AFTER_S):
    """Run ``fn()`` in a worker thread with a spinner.

    If it takes longer than ``slow_after`` seconds a toast tells the user
    the server is busy, so a slow CPU never looks like a frozen app.
    ``fn`` must not call Streamlit.
    """
    start = time.time()
    warned = False
    with cf.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn)
        with st.spinner(label, show_time=True):
            while True:
                try:
                    return future.result(timeout=0.25)
                except cf.TimeoutError:
                    if not warned and time.time() - start > slow_after:
                        warned = True
                        st.toast("Taking longer than usual: the server CPU "
                                 "is busy. Still working, please wait.",
                                 icon="⏳")


def tile(label: str, value, sub: str = "") -> str:
    """HTML for one stat tile."""
    return (f"<div class='sv-tile'><div class='k'>{html.escape(label)}</div>"
            f"<div class='v'>{html.escape(str(value))}</div>"
            f"<div class='s'>{html.escape(sub)}</div></div>")


def tiles(items: list[tuple], target=None) -> None:
    """A responsive grid of stat tiles: ``[(label, value, sub), ...]``.

    Three tiles always share one row, so they never split 2 + 1.
    """
    cls = "sv-tiles c3" if len(items) == 3 else "sv-tiles"
    (target or st).html(f"<div class='{cls}'>"
                        + "".join(tile(*item) for item in items) + "</div>")


def severity_badge(sev: str) -> str:
    """Coloured pill with icon + text (never colour alone)."""
    color = SEVERITY_COLOR.get(sev, "#9c9c9c")
    text_color = "#0b0b0b" if sev in ("low", "medium", "high") \
        else "#ffffff"
    return (f"<span class='sv-badge' style='background:{color};"
            f"color:{text_color}'>{SEVERITY_ICON.get(sev, '')} "
            f"{html.escape(sev.upper())}</span>")


def alert_card(v: dict) -> str:
    """HTML card for one violation / alert."""
    sev = v.get("severity", "low")
    title = v.get("title") or TITLES.get(v.get("type", ""), v.get("type"))
    when = str(v.get("time") or v.get("created_at") or "")
    when = when.replace("T", " ")[:19]
    parts = [v.get("message", ""), v.get("camera_id", ""), when]
    meta = " · ".join(html.escape(str(p)) for p in parts if p)
    return (f"<div class='sv-alert' style='border-color:"
            f"{SEVERITY_COLOR.get(sev, '#9c9c9c')}'>"
            f"{severity_badge(sev)} "
            f"<span class='t'>{html.escape(title)}</span>"
            f"<div class='m'>{meta}</div></div>")


def violations_frame(rows: list[dict]) -> pd.DataFrame:
    """Violation dicts -> display DataFrame (local time)."""
    if not rows:
        return pd.DataFrame(columns=["id", "time", "camera", "violation",
                                     "severity", "confidence", "zone",
                                     "acknowledged", "message", "snapshot"])
    df = pd.DataFrame(rows)
    local_tz = datetime.now().astimezone().tzinfo
    df["time"] = (pd.to_datetime(df["created_at"], utc=True)
                  .dt.tz_convert(local_tz).dt.tz_localize(None))
    df["violation"] = df["type"].map(TITLES).fillna(df["type"])
    df = df.rename(columns={"camera_id": "camera"})
    return df[["id", "time", "camera", "violation", "severity",
               "confidence", "zone", "acknowledged", "message", "snapshot",
               "type"]]


def plot_layout(fig, height: int = 320, title: str = ""):
    """Recessive chart chrome shared by all charts (transparent, so the
    HUD panel shows through)."""
    fig.update_layout(
        height=height, margin=dict(l=6, r=10, t=42 if title else 10, b=6),
        title=dict(text=title.upper(), x=0, xanchor="left",
                   font=dict(size=12, color=INK,
                             family="Orbitron, Segoe UI, sans-serif")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'Exo 2', Segoe UI, sans-serif", color=INK_2,
                  size=12),
        hoverlabel=dict(bgcolor=PAGE, font_color=INK, bordercolor=accent(),
                        font_family="'JetBrains Mono', monospace"),
        legend=dict(orientation="h", y=-0.2, x=0, font=dict(color=INK_2)),
        bargap=0.28)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=INK_2))
    return fig


CHART_CONFIG = {"displayModeBar": False, "responsive": True}


def chart(fig, target=None) -> None:
    """Render a Plotly figure without the toolbar (cleaner on mobile)."""
    (target or st).plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def seq_ramp(color: str, steps: int = 7) -> list[str]:
    """Single-hue sequential ramp from the panel colour to ``color`` and a
    light tint of it."""
    def mix(a: str, b: str, t: float) -> str:
        pa = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
        pb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * t):02x}"
                             for x, y in zip(pa, pb))
    half = steps // 2
    low = [mix(SURFACE, color, i / half) for i in range(half + 1)]
    high = [mix(color, "#ffffff", 0.6 * i / (steps - half - 1))
            for i in range(1, steps - half)]
    return low + high


# What a supervisor should check before acknowledging each violation.
REVIEW_GUIDE = {
    "no_helmet": "Open the snapshot and look at the highlighted head. "
                 "Bare head = real violation: brief the worker. Helmet "
                 "visible = false alarm.",
    "no_vest": "Check the torso for a hi-vis vest. People outside the "
               "work zone (passers-by, drivers) are not site staff.",
    "phone_usage": "Is the worker holding or looking at a phone while "
                   "working, walking or operating equipment?",
    "phone_in_restricted_zone": "A phone was seen inside a phone-free "
                                "zone. Confirm who carries it.",
    "restricted_area_entry": "Are the person's feet inside the red zone? "
                             "Check they hold a permit for this area.",
    "running": "Running or tracking jitter? Watch the feed around this "
               "time before acting.",
    "person_down": "URGENT: confirm the person is on the ground and "
                   "send first aid immediately.",
    "crowding": "Count the people in the snapshot against the area "
                "limit and spread the crew if needed.",
}


def sample_videos() -> list[Path]:
    """Demo clips in ``data/samples``."""
    return sorted(p for p in SAMPLES_DIR.glob("*")
                  if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})


def sample_images() -> list[Path]:
    """Demo images in ``data/samples``."""
    return sorted(p for p in SAMPLES_DIR.glob("*")
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def save_upload(upload) -> Path:
    """Persist a Streamlit upload to ``data/uploads`` and return the path."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c for c in Path(upload.name).name
                   if c.isalnum() or c in "._-") or "upload.mp4"
    path = UPLOAD_DIR / safe
    path.write_bytes(upload.getbuffer())
    return path
