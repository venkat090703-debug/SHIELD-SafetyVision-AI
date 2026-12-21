"""About: what S.H.I.E.L.D. Sentinel is and how it works."""

from __future__ import annotations

import html
import json

import streamlit as st

from dashboard import common as C
from dashboard import theme as T
from safetyvision.config import PROJECT_ROOT
from safetyvision.rules.policy import SEVERITIES, TITLES

STEPS = [
    ("01", "Capture", "Webcam, RTSP / IP cameras or video files are opened "
     "and validated (resolution, FPS, reconnect on drop-outs)."),
    ("02", "Enhance", "OpenCV resizes each frame, fixes brightness with "
     "gamma, and can boost contrast (CLAHE) or remove night noise."),
    ("03", "Detect", "A fine-tuned YOLOv8 model finds helmets, bare heads, "
     "vests and people; a second YOLOv8 model finds phones."),
    ("04", "Track", "Each person gets an ID across frames, so speed "
     "(running) and posture (falls) can be measured."),
    ("05", "Judge", "The rule engine links PPE to each person and checks "
     "zones and behaviour. A violation must repeat before it counts."),
    ("06", "Act", "Confirmed events are saved with a snapshot and sent as "
     "alerts (dashboard, log, email, SMS, webhook), with a cooldown."),
    ("07", "Review", "Supervisors audit, acknowledge and export events, "
     "and spot trends in the analytics."),
    ("08", "Learn", "New labelled photos are merged in and the model is "
     "fine-tuned again; a test-set score decides if it goes live."),
]

STACK = ["YOLOv8 (Ultralytics)", "PyTorch", "OpenCV", "FastAPI",
         "Streamlit", "Plotly", "SQLAlchemy", "PostgreSQL / SQLite",
         "AWS S3", "Docker", "pytest", "ruff (PEP 8)"]

CSS = """
<style>
.ab-lead {font-size:1.08rem; color:var(--ink); line-height:1.6;}
.ab-lead b {color:var(--accent);}
.ab-flow {display:grid; gap:var(--gap);
  grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));}
.ab-step {position:relative; background:var(--panel);
  border:1px solid var(--line); border-radius:var(--radius);
  padding:1rem 1.05rem 1.05rem; min-height:150px;}
.ab-step .n {font-family:var(--f-head); font-weight:900; font-size:1.9rem;
  color:transparent; -webkit-text-stroke:1px var(--accent);
  line-height:1;}
.ab-step .h {font-family:var(--f-head); font-weight:700;
  letter-spacing:.14em; text-transform:uppercase; color:#fff;
  margin:.45rem 0 .3rem; font-size:.9rem;}
.ab-step .d {color:var(--ink2); font-size:.92rem; line-height:1.45;}
.ab-step::after {content:"›"; position:absolute; right:12px; top:8px;
  color:var(--accent); font-size:1.4rem; opacity:.6;}
.ab-grid {display:grid; gap:.6rem;
  grid-template-columns:repeat(auto-fit, minmax(200px, 1fr));}
.ab-v {display:flex; align-items:center; justify-content:space-between;
  gap:.6rem; background:rgba(255,255,255,.03); border:1px solid
  var(--line); border-radius:10px; padding:.55rem .75rem;}
.ab-v span {color:var(--ink);}
.ab-chips {display:flex; flex-wrap:wrap; gap:.5rem;}
.ab-chip {font-family:var(--f-mono); font-size:.76rem; padding:.35rem .7rem;
  border-radius:999px; border:1px solid color-mix(in srgb, var(--accent)
  50%, transparent); color:var(--ink);
  background:color-mix(in srgb, var(--accent) 8%, transparent);}
.ab-name {font-family:var(--f-mono); color:var(--ink2); line-height:1.9;}
.ab-name b {font-family:var(--f-head); color:var(--accent);
  font-size:1.05rem;}
</style>
"""


def _metrics() -> list[tuple]:
    path = PROJECT_ROOT / "reports" / "evaluation.json"
    try:
        report = json.loads(path.read_text())
        ours = report["ppe_best"]
        helmet = ours["helmet"]["per_class"]
        return [("No-helmet accuracy", f"{helmet['NO-Hardhat']['mAP50']:.2f}",
                 "mAP50 · helmet test set"),
                ("Helmet accuracy", f"{helmet['Hardhat']['mAP50']:.2f}",
                 "mAP50 · helmet test set"),
                ("Vest accuracy",
                 f"{ours['ppe']['per_class']['Safety Vest']['mAP50']:.2f}",
                 "mAP50 · PPE Kit test set"),
                ("Speed", f"{ours['helmet']['speed_ms']['inference']:.0f} ms",
                 "per image on CPU")]
    except (OSError, KeyError, ValueError):
        return []


def render() -> None:
    """Page body."""
    C.header("About S.H.I.E.L.D.", "What this app is and how it works.",
             "about")
    st.html(CSS)
    severities = {
        "no_helmet": "high", "no_vest": "medium", "phone_usage": "medium",
        "phone_in_restricted_zone": "high",
        "restricted_area_entry": "critical", "running": "medium",
        "person_down": "critical", "crowding": "medium"}

    with C.panel("what"):
        C.panel_title("Mission brief")
        st.html(
            f"<div class='ab-lead'><b>{html.escape(T.APP_NAME)}</b> is a "
            "real-time AI safety monitor for construction sites, factories "
            "and warehouses. It watches CCTV feeds, finds workers without "
            "<b>helmets</b> or <b>safety vests</b>, people using "
            "<b>phones</b>, <b>entering restricted zones</b>, <b>running"
            "</b> or <b>falling</b>, and alerts supervisors within seconds. "
            "Every event is logged with a snapshot, so safety teams get an "
            "audit trail and trends instead of hours of video to watch."
            "</div>")

    with C.panel("how"):
        C.panel_title("How it works: the scanning pipeline")
        st.html("<div class='ab-flow'>" + "".join(
            f"<div class='ab-step'><div class='n'>{n}</div>"
            f"<div class='h'>{html.escape(h)}</div>"
            f"<div class='d'>{html.escape(d)}</div></div>"
            for n, h, d in STEPS) + "</div>")

    left, right = st.columns(2, gap="medium")
    with left:
        with C.panel("detects"):
            C.panel_title("What it detects")
            st.html("<div class='ab-grid'>" + "".join(
                f"<div class='ab-v'><span>{html.escape(TITLES[k])}</span>"
                f"{C.severity_badge(v)}</div>"
                for k, v in sorted(severities.items(),
                                   key=lambda kv: -SEVERITIES.index(kv[1])))
                + "</div>")
    with right:
        with C.panel("model"):
            C.panel_title("The AI model")
            metrics = _metrics()
            if metrics:
                C.tiles(metrics)
            st.html("<div class='sv-note'>YOLOv8n fine-tuned on 3 public "
                    "datasets (about 9,200 labelled site photos). Scores "
                    "are measured on held-out test images.</div>")

    left, right = st.columns(2, gap="medium")
    with left:
        with C.panel("use"):
            C.panel_title("How to use it")
            st.markdown(
                "1. **Cameras & Zones**: add a camera and draw its "
                "restricted zones.\n"
                "2. **Live Monitor** or **Camera Wall**: start scanning.\n"
                "3. **Image Scan**: check a single photo or the phone "
                "camera.\n"
                "4. **Violations**: open an event, check the snapshot and "
                "mark it reviewed.\n"
                "5. **Analytics**: find the riskiest cameras and hours.")
    with right:
        with C.panel("stack"):
            C.panel_title("Built with")
            st.html("<div class='ab-chips'>" + "".join(
                f"<span class='ab-chip'>{html.escape(s)}</span>"
                for s in STACK) + "</div>")
            st.html("<div class='ab-name' style='margin-top:.9rem'>"
                    "<b>S</b>afety · <b>H</b>azard · <b>I</b>dentification "
                    "· <b>E</b>quipment · <b>L</b>ive · <b>D</b>etection"
                    "</div>")
