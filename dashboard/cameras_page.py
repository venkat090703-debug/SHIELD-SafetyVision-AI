"""Cameras & Zones: add/edit cameras and draw zones as polygons."""

from __future__ import annotations

import json

import streamlit as st

from dashboard import common as C
from safetyvision.annotate import draw_zones
from safetyvision.rules.policy import TITLES, VIOLATION_TYPES
from safetyvision.rules.zones import CameraConfig, Zone
from safetyvision.video.ingest import SourceError, iter_frames, probe_source
from safetyvision.video.preprocess import bgr_to_rgb, resize_max

ZONE_HELP = ("JSON list of zones. Each zone: name, kind "
             "(restricted | phone_free) and a polygon of 3+ [x, y] points "
             "in 0-1 frame coordinates, e.g. [0.6, 0.5] = 60% across, "
             "halfway down.")


def _preview(source: str, zones: list[Zone]) -> None:
    """First frame of the source with the zones drawn on it."""
    try:
        frame = next(iter_frames(source, max_frames=1))[1]
    except (SourceError, StopIteration) as exc:
        st.warning(f"No preview: {exc or 'source gave no frame'}")
        return
    frame = resize_max(frame, 900)
    draw_zones(frame, zones)
    st.image(bgr_to_rgb(frame), width="stretch",
             caption="Zone preview on the first frame")


def render() -> None:
    """Page body."""
    C.header("Cameras & Zones",
             "Register feeds, mark restricted / phone-free zones, pick rules.")
    svc = C.services()
    cams = svc.db.list_cameras()
    names = {c["id"]: f"{c['name']} ({c['id']})" for c in cams}
    choice = st.selectbox("Camera", ["➕ New camera", *names],
                          index=1 if names else 0,
                          format_func=lambda k: names.get(k, k))
    current = next((c for c in cams if c["id"] == choice), None) or {
        "id": "", "name": "", "source": "", "location": "",
        "enabled": True, "zones": [], "rules": None}

    left, right = st.columns([1, 1.2])
    with left:
        cam_id = st.text_input("Camera ID", current["id"],
                               disabled=current["id"] != "",
                               help="Letters, digits, - and _ only.")
        name = st.text_input("Name", current["name"])
        source = st.text_input(
            "Source", current["source"],
            help="Webcam index (0), rtsp://… / http://… URL or a video "
                 "file path such as data/samples/hardhat.mp4")
        location = st.text_input("Location", current["location"])
        enabled = st.toggle("Enabled", current["enabled"])
        all_rules = current["rules"] is None
        use_all = st.toggle("Run every rule in the policy", all_rules)
        rules = None
        if not use_all:
            rules = st.multiselect("Rules for this camera", VIOLATION_TYPES,
                                   default=current["rules"] or [],
                                   format_func=lambda t: TITLES.get(t, t))
        zones_text = st.text_area("Zones (JSON)",
                                  json.dumps(current["zones"], indent=1),
                                  height=200, help=ZONE_HELP)
    try:
        zone_data = json.loads(zones_text or "[]")
        zones = [Zone(z["name"], z.get("kind", "restricted"), z["polygon"])
                 for z in zone_data]
        zone_error = None
    except (ValueError, KeyError, TypeError) as exc:
        zones, zone_error = [], str(exc)
    with right:
        if zone_error:
            st.error(f"Zone JSON problem: {zone_error}")
        elif source:
            _preview(source, zones)

    c1, c2, c3, _ = st.columns([1, 1, 1, 2])
    if c1.button("💾 Save", type="primary", width="stretch",
                 disabled=bool(zone_error)):
        cid = (cam_id or "").strip()
        if not cid or not all(ch.isalnum() or ch in "-_" for ch in cid):
            st.error("Camera ID is required (letters, digits, - and _).")
        elif not source.strip():
            st.error("Source is required.")
        else:
            cam = CameraConfig(cid, name or cid, source.strip(), location,
                               enabled, zones, rules)
            svc.db.upsert_camera(cam.to_dict())
            st.success(f"Saved {cid}.")
            st.rerun()
    if c2.button("🔍 Test source", width="stretch", disabled=not source):
        try:
            info = probe_source(source)
            st.success(f"OK · {info.kind} · {info.width}×{info.height} · "
                       f"{info.fps:.0f} fps")
        except SourceError as exc:
            st.error(str(exc))
    if current["id"] and c3.button("🗑 Delete", width="stretch"):
        svc.cameras.stop(current["id"])
        svc.db.delete_camera(current["id"])
        st.rerun()

    st.divider()
    st.markdown("**Example zone JSON**")
    st.code(json.dumps([{"name": "High-voltage room", "kind": "restricted",
                         "polygon": [[0.6, 0.4], [0.95, 0.4], [0.95, 0.95],
                                     [0.6, 0.95]]}], indent=1),
            language="json")
