"""Shared helpers for the Streamlit pages: services, styling, widgets."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from safetyvision.config import PROJECT_ROOT
from safetyvision.rules.policy import TITLES

# Chart / UI colours (dark mode steps of the validated reference palette).
SURFACE = "#191919"
PAGE = "#0b0b0b"
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
SERIES_1 = "#338ced"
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


CSS = f"""
<style>
.block-container {{padding-top: 4rem; max-width: 1400px;}}
.sv-tile {{background:{SURFACE}; border:1px solid rgba(255,255,255,.10);
  border-radius:10px; padding:14px 16px; height:100%;}}
.sv-tile .k {{color:{INK_2}; font-size:.78rem; letter-spacing:.04em;
  text-transform:uppercase;}}
.sv-tile .v {{color:{INK}; font-size:1.7rem; font-weight:650;
  line-height:1.25; margin-top:2px;}}
.sv-tile .s {{color:{INK_2}; font-size:.8rem;}}
.sv-badge {{display:inline-block; padding:2px 9px; border-radius:999px;
  font-size:.75rem; font-weight:600; color:#0b0b0b;}}
.sv-alert {{border-left:4px solid; background:{SURFACE}; border-radius:6px;
  padding:8px 12px; margin-bottom:8px; font-size:.86rem;}}
.sv-alert .t {{font-weight:650; color:{INK};}}
.sv-alert .m {{color:{INK_2};}}
.sv-hero {{font-size:1.9rem; font-weight:700; margin-bottom:0;}}
.sv-sub {{color:{INK_2}; margin-top:2px;}}
[data-testid='stSidebarHeader'] img {{height: 2.6rem; max-width: 100%;}}
</style>
"""


def apply_style() -> None:
    """Inject the shared CSS."""
    st.html(CSS)


def header(title: str, subtitle: str = "") -> None:
    """Page title block."""
    st.html(f"<div class='sv-hero'>{html.escape(title)}</div>"
            + (f"<div class='sv-sub'>{html.escape(subtitle)}</div>"
               if subtitle else ""))


def tile(label: str, value, sub: str = "") -> str:
    """HTML for one stat tile."""
    return (f"<div class='sv-tile'><div class='k'>{html.escape(label)}</div>"
            f"<div class='v'>{html.escape(str(value))}</div>"
            f"<div class='s'>{html.escape(sub)}</div></div>")


def tiles(items: list[tuple]) -> None:
    """A row of stat tiles: ``[(label, value, sub), ...]``."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            st.html(tile(*item))


def severity_badge(sev: str) -> str:
    """Coloured pill with icon + text (never colour alone)."""
    color = SEVERITY_COLOR.get(sev, "#9c9c9c")
    text_color = "#0b0b0b" if sev in ("medium", "high") else "#ffffff"
    return (f"<span class='sv-badge' style='background:{color};"
            f"color:{text_color}'>{SEVERITY_ICON.get(sev, '')} "
            f"{html.escape(sev.upper())}</span>")


def alert_card(v: dict) -> str:
    """HTML card for one violation / alert."""
    sev = v.get("severity", "low")
    title = v.get("title") or TITLES.get(v.get("type", ""), v.get("type"))
    when = v.get("time") or v.get("created_at", "")
    if isinstance(when, str) and "T" in when:
        when = when.replace("T", " ")[:19]
    return (f"<div class='sv-alert' style='border-color:"
            f"{SEVERITY_COLOR.get(sev, '#9c9c9c')}'>"
            f"{severity_badge(sev)} "
            f"<span class='t'>{html.escape(title)}</span>"
            f"<div class='m'>{html.escape(str(v.get('message', '')))} · "
            f"{html.escape(str(v.get('camera_id', '')))} · "
            f"{html.escape(str(when))}</div></div>")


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
    """Recessive dark chart chrome shared by all charts."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36 if title else 10, b=8),
        title=dict(text=title, font=dict(size=14, color=INK), x=0,
                   xanchor="left"),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif",
                  color=INK_2, size=12),
        hoverlabel=dict(bgcolor="#0b0b0b", font_color=INK,
                        bordercolor=AXIS),
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(color=INK_2)),
        bargap=0.25)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False,
                     tickfont=dict(color=INK_2))
    return fig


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
