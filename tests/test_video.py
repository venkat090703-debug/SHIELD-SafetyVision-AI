"""Stream ingestion and preprocessing."""

import time

import numpy as np
import pytest

from safetyvision.video.ingest import (
    FrameReader,
    SourceError,
    iter_frames,
    parse_source,
    probe_source,
)
from safetyvision.video.preprocess import (
    Preprocessor,
    apply_clahe,
    auto_brightness,
    mean_brightness,
    normalize,
    resize_max,
)


def test_parse_source_kinds(video_file):
    assert parse_source(0) == (0, "webcam")
    assert parse_source(" 1 ") == (1, "webcam")
    assert parse_source("rtsp://cam/1")[1] == "stream"
    assert parse_source(str(video_file))[1] == "file"


@pytest.mark.parametrize("bad", ["", "notes.txt", "missing_video.mp4"])
def test_parse_source_rejects(bad):
    with pytest.raises(SourceError):
        parse_source(bad)


def test_probe_file(video_file):
    info = probe_source(str(video_file))
    assert (info.width, info.height) == (320, 240)
    assert info.kind == "file" and not info.is_live
    assert info.frame_count == 20
    assert info.fps == pytest.approx(10, abs=0.5)


def test_iter_frames_skip_and_limit(video_file):
    frames = list(iter_frames(str(video_file), frame_skip=1))
    assert [i for i, _ in frames][:3] == [0, 2, 4]
    assert len(frames) == 10
    assert len(list(iter_frames(str(video_file), max_frames=3))) == 3


def test_frame_reader_reads_and_stops(video_file):
    reader = FrameReader(str(video_file), loop_file=True).start()
    deadline = time.time() + 5
    frame = None
    while frame is None and time.time() < deadline:
        _, frame = reader.read()
        time.sleep(0.05)
    reader.stop()
    assert frame is not None and frame.shape == (240, 320, 3)


def test_resize_max_keeps_ratio():
    img = np.zeros((720, 1280, 3), np.uint8)
    assert resize_max(img, 640).shape == (360, 640, 3)
    assert resize_max(img, 2000) is img


def test_auto_brightness_lifts_dark_frames():
    dark = np.full((100, 100, 3), 30, np.uint8)
    fixed = auto_brightness(dark)
    assert mean_brightness(fixed) > mean_brightness(dark) + 40
    ok = np.full((100, 100, 3), 120, np.uint8)
    assert auto_brightness(ok) is ok


def test_clahe_and_normalize_shapes():
    img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
    assert apply_clahe(img).shape == img.shape
    norm = normalize(img)
    assert norm.dtype == np.float32 and norm.max() <= 1.0


def test_preprocessor_handles_gray_and_empty():
    pre = Preprocessor(max_width=50, clahe=True, denoise=True)
    out = pre(np.full((40, 100), 100, np.uint8))
    assert out.shape == (20, 50, 3)
    with pytest.raises(ValueError):
        pre(np.zeros((0, 0, 3), np.uint8))
