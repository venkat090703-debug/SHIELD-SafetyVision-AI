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


def _pick_source() -> CameraConfig | None:
    """Sidebar-free source picker; returns a camera config to run."""
    svc = C.services()
    cams = svc.camera_configs()
    kind = st.radio("Video source", ["Configured camera", "Sample / upload "
                    "video", "RTSP / HTTP stream", "Webcam"],
                    horizontal=True)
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
             "Real-time PPE, phone, zone and behaviour checks on one feed.")
    camera = _pick_source()

    with st.expander("Processing options", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        frame_skip = c1.slider("Process every Nth frame", 1, 10, 3,
                               help="Higher = faster on CPU, fewer checks.")
        max_width = c2.select_slider("Max frame width",
                                     [480, 640, 800, 960, 1280], 960)
        clahe = c3.toggle("Contrast boost (CLAHE)", False)
        denoise = c4.toggle("Denoise (night feeds)", False)
        record = st.toggle("Record violations (DB + snapshots + alerts)",
                           True)
        max_seconds = st.slider("Stop automatically after (seconds)", 10,
                                600, 120)

    start_col, stop_col, _ = st.columns([1, 1, 4])
    start = start_col.button("▶ Start", type="primary",
                             disabled=camera is None,
                             width="stretch")
    stop_col.button("■ Stop", width="stretch")   # rerun = stop

    left, right = st.columns([2.2, 1])
    frame_slot = left.empty()
    stats_slot = right.empty()
    alerts_title = right.empty()
    alerts_slot = right.empty()

    if not start or camera is None:
        frame_slot.info("Pick a source and press **Start**. "
                        "Press **Stop** at any time.")
        return

    try:
        info = probe_source(camera.source)
    except SourceError as exc:
        st.error(f"Cannot use this source: {exc}")
        return
    st.caption(f"Source OK · {info.kind} · {info.width}×{info.height} · "
               f"{info.fps:.0f} fps"
               + (f" · {info.frame_count} frames" if info.frame_count else ""))

    try:
        C.detector()
    except ModelLoadError as exc:
        st.error(f"Model could not be loaded: {exc}")
        return
    pipeline = C.services().make_pipeline(
        camera, Preprocessor(max_width=max_width, clahe=clahe,
                             denoise=denoise))
    feed: list[dict] = []
    started = time.time()
    try:
        for index, frame in iter_frames(camera.source,
                                        frame_skip=frame_skip - 1):
            # Files run on their own timeline (speed / debounce stay right
            # however fast the CPU is); live sources use the wall clock.
            ts = started + index / info.fps if not info.is_live else None
            result = pipeline.process(frame, timestamp=ts, record=record)
            frame_slot.image(bgr_to_rgb(result.annotated),
                             width="stretch")
            people = sum(1 for d in result.detections
                         if d.label == L.PERSON)
            with stats_slot.container():
                C.tiles([("FPS", f"{result.fps:.1f}",
                          f"{result.latency_ms:.0f} ms / frame"),
                         ("People", people, ""),
                         ("Now", len(result.violations), "violations")])
            for event in result.new_events:
                feed.insert(0, event)
                st.toast(f"{event['title']} · {camera.name}",
                         icon="🚨" if event["severity"] in
                         ("high", "critical") else "⚠️")
            alerts_title.markdown(f"**Events this session: {len(feed)}**")
            alerts_slot.html("".join(C.alert_card(v) for v in feed[:8])
                             or "<div class='sv-sub'>No violations yet."
                                "</div>")
            if time.time() - started > max_seconds:
                st.info("Time limit reached - press Start to continue.")
                break
    except SourceError as exc:
        st.error(str(exc))
    st.success(f"Finished · {pipeline.frames_processed} frames processed · "
               f"{pipeline.total_events} violation events recorded.")
