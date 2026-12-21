"""Live Monitor: run the full pipeline on one feed inside the dashboard."""

from __future__ import annotations

import time

import streamlit as st

from dashboard import common as C
from safetyvision.detection import labels as L
from safetyvision.detection.detector import ModelLoadError
from safetyvision.rules.zones import CameraConfig
from safetyvision.video.ingest import SourceError, iter_frames, probe_source
from safetyvision.video.preprocess import Preprocessor, bgr_to_rgb

SLOW_MS = 2500      # a frame slower than this counts as "slow"


def _pick_source() -> CameraConfig | None:
    """Sidebar-free source picker; returns a camera config to run."""
    svc = C.services()
    cams = svc.camera_configs()
    kind = st.radio("Video source", ["Configured camera", "Sample / upload "
                    "video", "RTSP / HTTP stream", "Webcam"],
                    horizontal=True, label_visibility="collapsed")
    if kind == "Configured camera":
        if not cams:
            st.info("No cameras yet - add one on the Cameras & Zones page.")
            return None
        names = {f"{c.name} ({c.id})": c for c in cams}
        return names[st.selectbox("Camera", list(names))]
    if kind == "Sample / upload video":
        samples = C.sample_videos()
        upload = st.file_uploader("Upload a video (MP4/AVI/MOV/MKV)",
                                  type=["mp4", "avi", "mov", "mkv"])
        if upload is not None:
            path = C.save_upload(upload)
        elif samples:
            path = st.selectbox("…or pick a sample clip", samples,
                                format_func=lambda p: p.name)
        else:
            return None
        return CameraConfig("upload", f"Video: {path.name}", str(path))
    if kind == "RTSP / HTTP stream":
        url = st.text_input("Stream URL",
                            placeholder="rtsp://user:pass@192.168.1.20:554/stream1")
        return CameraConfig("rtsp", "Network stream", url) if url else None
    index = st.number_input("Webcam index", 0, 9, 0)
    st.caption("Webcams work when the dashboard runs on your own machine. "
               "On a cloud server use *Image Check → Browser camera*.")
    return CameraConfig("webcam", f"Webcam {index}", str(index))


def render() -> None:
    """Page body."""
    C.header("Live Monitor",
             "Real-time PPE, phone, zone and behaviour checks on one feed.",
             "live")
    with C.panel("source"):
        C.panel_title("Signal source")
        camera = _pick_source()
        with st.expander("Processing options", expanded=False):
            c1, c2 = st.columns(2)
            frame_skip = c1.slider("Process every Nth frame", 1, 10, 3,
                                   help="Higher = faster on CPU, fewer "
                                        "checks.")
            max_width = c2.select_slider("Max frame width",
                                         [480, 640, 800, 960, 1280], 800)
            c3, c4 = st.columns(2)
            clahe = c3.toggle("Contrast boost (CLAHE)", False)
            denoise = c4.toggle("Denoise (night feeds)", False)
            record = st.toggle("Record violations (DB + snapshots + "
                               "alerts)", True)
            max_seconds = st.slider("Stop automatically after (seconds)",
                                    10, 600, 120)
        start_col, stop_col = st.columns(2)
        start = start_col.button("▶ Start scan", type="primary",
                                 disabled=camera is None, width="stretch")
        stop_col.button("■ Stop", width="stretch")   # rerun = stop

    left, right = st.columns([2.1, 1], gap="medium")
    with left:
        with C.panel("feed"):
            C.panel_title("Feed")
            frame_slot = st.empty()
            caption_slot = st.empty()
    with right:
        with C.panel("telemetry"):
            C.panel_title("Telemetry")
            stats_slot = st.empty()
            slow_slot = st.empty()
            alerts_title = st.empty()
            alerts_slot = st.empty()

    if not start or camera is None:
        frame_slot.html("<div class='sv-note'>Pick a source and press "
                        "<b>Start scan</b>. Press <b>Stop</b> at any time."
                        "</div>")
        C.tiles([("FPS", "--", "standby"), ("People", "--", ""),
                 ("Now", "--", "violations")], stats_slot)
        return

    try:
        info = C.run_with_notice(lambda: probe_source(camera.source),
                                 "Connecting to the source ...")
    except SourceError as exc:
        st.error(f"Cannot use this source: {exc}")
        return
    caption_slot.caption(
        f"Source OK · {info.kind} · {info.width}×{info.height} · "
        f"{info.fps:.0f} fps"
        + (f" · {info.frame_count} frames" if info.frame_count else ""))

    svc = C.services()
    try:
        C.run_with_notice(lambda: svc.detector, "Loading the AI models ...")
    except ModelLoadError as exc:
        st.error(f"Model could not be loaded: {exc}")
        return
    pipeline = C.services().make_pipeline(
        camera, Preprocessor(max_width=max_width, clahe=clahe,
                             denoise=denoise))
    feed: list[dict] = []
    started = time.time()
    slow_frames = 0
    warned = False
    try:
        for index, frame in iter_frames(camera.source,
                                        frame_skip=frame_skip - 1):
            # Files run on their own timeline (speed / debounce stay right
            # however fast the CPU is); live sources use the wall clock.
            ts = started + index / info.fps if not info.is_live else None
            result = pipeline.process(frame, timestamp=ts, record=record)
            frame_slot.image(bgr_to_rgb(result.annotated),
                             width="stretch", output_format="JPEG")
            people = sum(1 for d in result.detections
                         if d.label == L.PERSON)
            C.tiles([("FPS", f"{result.fps:.1f}",
                      f"{result.latency_ms:.0f} ms / frame"),
                     ("People", people, "in view"),
                     ("Now", len(result.violations), "violations")],
                    stats_slot)
            # Tell the user when processing is slower than usual.
            slow_frames = slow_frames + 1 if result.latency_ms > SLOW_MS \
                else 0
            if slow_frames >= 3:
                slow_slot.html(
                    "<div class='sv-slow'>⏳ SLOW LINK · "
                    f"{result.latency_ms / 1000:.1f} s per frame. The CPU "
                    "is busy; raise <b>Process every Nth frame</b> or lower "
                    "the frame width.</div>")
                if not warned:
                    warned = True
                    st.toast("Processing is slower than usual: the server "
                             "CPU is busy.", icon="⏳")
            elif slow_frames == 0:
                slow_slot.empty()
            for event in result.new_events:
                feed.insert(0, event)
                st.toast(f"{event['title']} · {camera.name}",
                         icon="🚨" if event["severity"] in
                         ("high", "critical") else "⚠️")
            alerts_title.html(f"<div class='sv-ptitle'>Events this "
                              f"session · {len(feed)}</div>")
            alerts_slot.html("".join(C.alert_card(v) for v in feed[:6])
                             or "<div class='sv-note'>No violations yet."
                                "</div>")
            if time.time() - started > max_seconds:
                st.info("Time limit reached - press Start to continue.")
                break
    except SourceError as exc:
        st.error(str(exc))
    st.success(f"Finished · {pipeline.frames_processed} frames processed · "
               f"{pipeline.total_events} violation events recorded.")
