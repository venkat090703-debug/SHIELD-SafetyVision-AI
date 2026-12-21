"""Image Check: run detection + rules on photos or the browser camera."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import common as C
from safetyvision.detection.detector import ModelLoadError
from safetyvision.rules.zones import CameraConfig
from safetyvision.video.preprocess import bgr_to_rgb

MIN_WIDTH = 960


def _decode(data: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _upscale(image: np.ndarray) -> np.ndarray:
    """Enlarge small photos so the drawn labels stay readable."""
    height, width = image.shape[:2]
    if width >= MIN_WIDTH:
        return image
    factor = MIN_WIDTH / width
    size = (MIN_WIDTH, round(height * factor))
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)


def _analyse(image: np.ndarray, name: str, record: bool, n: int) -> None:
    camera = CameraConfig("image-check", "Image check", "upload")
    pipeline = C.services().make_pipeline(camera)
    image = _upscale(image)
    result = C.run_with_notice(
        lambda: pipeline.process(image, debounce=False, record=record),
        f"Scanning {name} ...")
    with C.panel(f"result_{n}"):
        C.panel_title(f"Scan result · {name}")
        left, right = st.columns([1.6, 1], gap="medium")
        left.image(bgr_to_rgb(result.annotated), width="stretch",
                   output_format="JPEG")
        with right:
            people = sum(1 for d in result.detections
                         if d.label == "person")
            C.tiles([("Violations", len(result.violations), "found"),
                     ("People", people, "detected"),
                     ("Time", f"{result.latency_ms / 1000:.1f} s",
                      "AI scan")])
            if result.violations:
                st.html("".join(C.alert_card(v.to_dict())
                                for v in result.violations))
            else:
                st.success("No safety violation found.")
            if result.detections:
                with st.expander("Detected objects"):
                    df = pd.DataFrame([d.to_dict()
                                       for d in result.detections])
                    st.dataframe(df[["label", "confidence", "source"]],
                                 hide_index=True, width="stretch")


def render() -> None:
    """Page body."""
    C.header("Image Scan",
             "Upload photos, use the phone / browser camera or try a "
             "sample.", "image")
    images: list[tuple[str, np.ndarray]] = []
    with C.panel("input"):
        C.panel_title("Scan input")
        record = st.toggle("Record violations to the log", False)
        tab_sample, tab_up, tab_cam = st.tabs(["Samples", "Upload",
                                               "Camera"])
        with tab_up:
            files = st.file_uploader("Images (JPG / PNG)",
                                     type=["jpg", "jpeg", "png", "bmp",
                                           "webp"],
                                     accept_multiple_files=True)
            for f in files or []:
                img = _decode(f.getvalue())
                if img is None:
                    st.error(f"{f.name} is not a readable image.")
                else:
                    images.append((f.name, img))
        with tab_cam:
            shot = st.camera_input("Take a photo")
            if shot is not None:
                img = _decode(shot.getvalue())
                if img is not None:
                    images.append(("camera", img))
        with tab_sample:
            samples = C.sample_images()
            if samples:
                pick = st.selectbox("Sample image", samples,
                                    format_func=lambda p: p.name)
                if st.button("⌖ Scan sample", type="primary",
                             width="stretch"):
                    img = cv2.imread(str(pick))
                    if img is not None:
                        images.append((pick.name, img))
            else:
                st.info("No sample images in data/samples.")
    if not images:
        return
    svc = C.services()
    try:
        C.run_with_notice(lambda: svc.detector, "Loading the AI models ...")
    except ModelLoadError as exc:
        st.error(f"Model could not be loaded: {exc}")
        return
    for n, (name, img) in enumerate(images[:10]):
        _analyse(img, name, record, n)
    if len(images) > 10:
        st.warning("Only the first 10 images were analysed.")
