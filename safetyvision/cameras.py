"""Multi-camera manager.

Each camera gets a ``CameraWorker`` thread: a ``FrameReader`` pulls frames
in its own thread (newest frame only), the worker runs the pipeline on the
newest frame and keeps the latest annotated JPEG for streaming. One shared
detector serves all cameras (its lock serialises inference), so adding a
camera costs a thread, not another copy of the model.
"""

from __future__ import annotations

import threading
import time

import cv2

from safetyvision.logging_utils import get_logger
from safetyvision.pipeline import MonitoringPipeline
from safetyvision.video.ingest import FrameReader, SourceError

log = get_logger(__name__)


class CameraWorker:
    """Processes one camera in a background thread."""

    def __init__(self, pipeline: MonitoringPipeline, loop_file: bool = True,
                 max_fps: float = 10.0):
        self.pipeline = pipeline
        self.camera = pipeline.camera
        self.loop_file = loop_file
        self.min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
        self.reader: FrameReader | None = None
        self._jpeg: bytes | None = None
        self._summary: dict = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        self.started_at: float | None = None

    @property
    def running(self) -> bool:
        """Is the worker thread alive?"""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Validate the source and start processing.

        Raises:
            SourceError: if the camera source cannot be opened.
        """
        self.reader = FrameReader(self.camera.source,
                                  loop_file=self.loop_file).start()
        self._stop.clear()
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"cam-{self.camera.id}")
        self._thread.start()

    def _run(self) -> None:
        last_id = -1
        while not self._stop.is_set():
            frame_id, frame = self.reader.read()
            if frame is None or frame_id == last_id:
                if self.reader.finished:
                    self.error = self.reader.error or "Video ended."
                    break
                time.sleep(0.01)
                continue
            last_id = frame_id
            t0 = time.perf_counter()
            try:
                result = self.pipeline.process(frame)
            except Exception as exc:
                log.exception("Camera %s failed on a frame", self.camera.id)
                self.error = str(exc)
                time.sleep(0.5)
                continue
            ok, buf = cv2.imencode(".jpg", result.annotated,
                                   [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._lock:
                if ok:
                    self._jpeg = buf.tobytes()
                self._summary = result.summary()
            wait = self.min_interval - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        self.reader.stop()

    def stop(self) -> None:
        """Stop the worker and its reader."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.reader is not None:
            self.reader.stop()

    def latest_jpeg(self) -> bytes | None:
        """Newest annotated frame as JPEG bytes."""
        with self._lock:
            return self._jpeg

    def status(self) -> dict:
        """Live status for the API / dashboard."""
        with self._lock:
            summary = dict(self._summary)
        return {"camera_id": self.camera.id, "running": self.running,
                "error": self.error,
                "frames": self.pipeline.frames_processed,
                "events": self.pipeline.total_events,
                "fps": summary.get("fps", 0.0),
                "latency_ms": summary.get("latency_ms", 0.0),
                "detections": summary.get("detections", {}),
                "violations": summary.get("violations", [])}


class CameraManager:
    """Start / stop / query many camera workers."""

    def __init__(self, pipeline_factory):
        """``pipeline_factory(camera_config) -> MonitoringPipeline``."""
        self.factory = pipeline_factory
        self.workers: dict[str, CameraWorker] = {}
        self._lock = threading.Lock()

    def start(self, camera) -> CameraWorker:
        """Start (or restart) a camera."""
        with self._lock:
            old = self.workers.pop(camera.id, None)
        if old is not None:
            old.stop()
        worker = CameraWorker(self.factory(camera))
        try:
            worker.start()
        except SourceError:
            raise
        with self._lock:
            self.workers[camera.id] = worker
        log.info("Camera %s started (%s)", camera.id, camera.source)
        return worker

    def stop(self, camera_id: str) -> bool:
        """Stop a camera; False if it was not running."""
        with self._lock:
            worker = self.workers.pop(camera_id, None)
        if worker is None:
            return False
        worker.stop()
        return True

    def stop_all(self) -> None:
        """Stop every camera."""
        for cam_id in list(self.workers):
            self.stop(cam_id)

    def get(self, camera_id: str) -> CameraWorker | None:
        """Worker for a camera, if running."""
        return self.workers.get(camera_id)

    def statuses(self) -> list[dict]:
        """Status of every worker."""
        return [w.status() for w in list(self.workers.values())]
