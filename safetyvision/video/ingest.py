"""Video stream ingestion.

Accepts three kinds of source, all through OpenCV:

* a webcam index such as ``0`` (or the string ``"0"``),
* a network stream URL (``rtsp://``, ``rtmp://``, ``http(s)://``),
* a video file path (MP4, AVI, MOV, MKV ...).

``probe_source`` checks a source before it is used (is it reachable, what
resolution and frame rate does it have). ``FrameReader`` reads frames in a
background thread and keeps only the newest one, so a slow detector never
falls behind a live camera: old frames are dropped instead of queued.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from safetyvision.logging_utils import get_logger

log = get_logger(__name__)

STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "udp://")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".webm"}
MIN_WIDTH, MIN_HEIGHT = 160, 120


class SourceError(RuntimeError):
    """Raised when a video source cannot be opened or is unusable."""


@dataclass
class StreamInfo:
    """What ``probe_source`` learned about a source."""

    source: str
    kind: str            # "webcam" | "stream" | "file"
    width: int
    height: int
    fps: float
    frame_count: int     # 0 for live sources

    @property
    def is_live(self) -> bool:
        """True for webcams and network streams."""
        return self.kind != "file"


def parse_source(source: str | int) -> tuple[str | int, str]:
    """Turn user input into an OpenCV source and its kind.

    Args:
        source: webcam index, stream URL or file path.

    Returns:
        ``(cv2_source, kind)`` where kind is webcam, stream or file.

    Raises:
        SourceError: for an empty value, an unknown file type or a file
            that does not exist.
    """
    if isinstance(source, int):
        return source, "webcam"
    text = str(source).strip()
    if not text:
        raise SourceError("Empty video source.")
    if text.isdigit():
        return int(text), "webcam"
    if text.lower().startswith(STREAM_PREFIXES):
        return text, "stream"
    path = Path(text)
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise SourceError(f"Unsupported video type: {path.suffix or text}")
    if not path.exists():
        raise SourceError(f"Video file not found: {path}")
    return str(path), "file"


def open_capture(source: str | int) -> tuple[cv2.VideoCapture, str]:
    """Open a ``cv2.VideoCapture`` for ``source``.

    Raises:
        SourceError: if OpenCV cannot open it.
    """
    cv_source, kind = parse_source(source)
    if kind == "stream":
        cap = cv2.VideoCapture(cv_source, cv2.CAP_FFMPEG)
        # Keep only the newest frame in the driver buffer (lower latency).
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(cv_source)
    if not cap.isOpened():
        cap.release()
        raise SourceError(f"Could not open video source: {source}")
    return cap, kind


def probe_source(source: str | int) -> StreamInfo:
    """Validate a source: open it, read one frame and report its format.

    Raises:
        SourceError: if it cannot be opened, yields no frame or the
            resolution is below ``MIN_WIDTH`` x ``MIN_HEIGHT``.
    """
    cap, kind = open_capture(source)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise SourceError(
                f"Source opened but returned no frames: {source}")
        height, width = frame.shape[:2]
        if width < MIN_WIDTH or height < MIN_HEIGHT:
            raise SourceError(
                f"Resolution {width}x{height} is below the minimum "
                f"{MIN_WIDTH}x{MIN_HEIGHT}.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not 1.0 <= fps <= 240.0:   # many webcams/streams report 0
            fps = 25.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return StreamInfo(str(source), kind, width, height, float(fps),
                          count if kind == "file" else 0)
    finally:
        cap.release()


def iter_frames(source: str | int, frame_skip: int = 0,
                max_frames: int | None = None):
    """Yield ``(index, frame)`` from a source synchronously.

    Good for files and offline processing; every ``frame_skip + 1``-th
    frame is yielded. For live cameras prefer ``FrameReader``.
    """
    cap, _ = open_capture(source)
    index = -1
    produced = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if frame_skip and index % (frame_skip + 1):
                continue
            yield index, frame
            produced += 1
            if max_frames is not None and produced >= max_frames:
                break
    finally:
        cap.release()


class FrameReader:
    """Read frames from a source in a background thread.

    Only the most recent frame is kept. A live source that drops is
    reopened automatically (up to ``max_reconnects`` times); a file is
    either looped (``loop_file=True``) or ends the reader.
    """

    def __init__(self, source: str | int, loop_file: bool = False,
                 max_reconnects: int = 5, reconnect_delay: float = 2.0):
        self.source = source
        self.loop_file = loop_file
        self.max_reconnects = max_reconnects
        self.reconnect_delay = reconnect_delay
        self.info = probe_source(source)
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.finished = False
        self.error: str | None = None

    def start(self) -> "FrameReader":
        """Start the reading thread."""
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"reader-{self.source}")
        self._thread.start()
        return self

    def _run(self) -> None:
        reconnects = 0
        cap: cv2.VideoCapture | None = None
        # Files are paced to their own fps so playback looks real-time.
        delay = 1.0 / self.info.fps if not self.info.is_live else 0.0
        while not self._stop.is_set():
            if cap is None:
                try:
                    cap, _ = open_capture(self.source)
                except SourceError as exc:
                    self.error = str(exc)
                    break
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                if not self.info.is_live:
                    if self.loop_file:
                        continue
                    break
                reconnects += 1
                if reconnects > self.max_reconnects:
                    self.error = "Stream lost and reconnect attempts used up."
                    break
                log.warning("Stream %s dropped, reconnecting (%d/%d)",
                            self.source, reconnects, self.max_reconnects)
                time.sleep(self.reconnect_delay)
                continue
            reconnects = 0
            with self._lock:
                self._frame = frame
                self._frame_id += 1
            if delay:
                time.sleep(delay)
        if cap is not None:
            cap.release()
        self.finished = True

    def read(self) -> tuple[int, np.ndarray | None]:
        """Return ``(frame_id, frame)`` of the newest frame (copy)."""
        with self._lock:
            if self._frame is None:
                return self._frame_id, None
            return self._frame_id, self._frame.copy()

    def stop(self) -> None:
        """Stop the thread and release the source."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
