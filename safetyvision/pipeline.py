"""Per-frame processing pipeline.

    frame -> preprocess -> detect -> rule engine -> (event gate)
          -> snapshot + database + alerts -> annotated frame

``MonitoringPipeline`` is used the same way by the Streamlit dashboard,
the FastAPI service, the CLI (``scripts/run_monitor.py``) and the notebook.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from safetyvision.alerts.manager import AlertManager, CooldownGate
from safetyvision.annotate import annotate
from safetyvision.detection.detector import SafetyDetector
from safetyvision.detection.types import Detection
from safetyvision.logging_utils import get_logger
from safetyvision.rules.engine import RuleEngine, Violation
from safetyvision.rules.zones import CameraConfig
from safetyvision.storage.db import Database
from safetyvision.storage.snapshots import SnapshotStore
from safetyvision.video.preprocess import Preprocessor

log = get_logger(__name__)


@dataclass
class FrameResult:
    """Everything produced for one frame."""

    annotated: np.ndarray
    detections: list[Detection]
    violations: list[Violation]          # confirmed this frame
    new_events: list[dict] = field(default_factory=list)   # stored events
    latency_ms: float = 0.0
    fps: float = 0.0

    def summary(self) -> dict:
        """Small JSON-friendly summary."""
        counts: dict[str, int] = {}
        for det in self.detections:
            counts[det.label] = counts.get(det.label, 0) + 1
        return {"detections": counts,
                "violations": [v.to_dict() for v in self.violations],
                "new_events": self.new_events,
                "latency_ms": round(self.latency_ms, 1),
                "fps": round(self.fps, 2)}


class MonitoringPipeline:
    """Runs detection + rules + storage + alerts for one camera."""

    def __init__(self, camera: CameraConfig, detector: SafetyDetector,
                 policy: dict | None = None, db: Database | None = None,
                 snapshots: SnapshotStore | None = None,
                 alerts: AlertManager | None = None,
                 preprocessor: Preprocessor | None = None,
                 event_cooldown_s: float = 30.0):
        self.camera = camera
        self.detector = detector
        self.engine = RuleEngine(camera, policy)
        self.db = db
        self.snapshots = snapshots
        self.alerts = alerts
        self.preprocess = preprocessor or Preprocessor()
        # One stored *event* per violation key per cooldown period;
        # confirmed violations still show on every frame.
        self.events = CooldownGate(event_cooldown_s)
        self._times: deque = deque(maxlen=20)
        self.frames_processed = 0
        self.total_events = 0

    def _fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0

    def process(self, frame: np.ndarray, timestamp: float | None = None,
                debounce: bool = True, record: bool = True) -> FrameResult:
        """Process one BGR frame.

        Args:
            frame: raw frame from any source.
            timestamp: capture time (now if omitted).
            debounce: False for single images.
            record: False to skip DB/snapshots/alerts (preview only).
        """
        ts = time.time() if timestamp is None else timestamp
        start = time.perf_counter()
        image = self.preprocess(frame)
        detections = self.detector.detect(image)
        h, w = image.shape[:2]
        violations = self.engine.evaluate(detections, (w, h), ts,
                                          debounce=debounce)
        self._times.append(time.perf_counter())
        fps = self._fps()
        annotated = annotate(image, detections, violations,
                             self.camera.zones, self.camera.name, fps)
        events = self._record(violations, annotated) if record else []
        self.frames_processed += 1
        return FrameResult(annotated, detections, violations, events,
                           (time.perf_counter() - start) * 1000, fps)

    def _record(self, violations: list[Violation],
                annotated: np.ndarray) -> list[dict]:
        events = []
        for vio in violations:
            if not self.events.allow(vio.key, vio.timestamp):
                continue
            data = vio.to_dict()
            data["key"] = vio.key
            snap_ref, snap_file = None, None
            if self.snapshots is not None:
                try:
                    snap_ref = self.snapshots.save(annotated, self.camera.id,
                                                   vio.type)
                    local = self.snapshots.resolve(snap_ref)
                    snap_file = str(local) if local else None
                except Exception as exc:
                    log.error("Snapshot failed: %s", exc)
            vid = None
            if self.db is not None:
                try:
                    vid = self.db.add_violation(data, snap_ref)
                except Exception as exc:
                    log.error("Could not store violation: %s", exc)
            if self.alerts is not None:
                self.alerts.notify(data, self.camera.to_dict(), vid,
                                   snap_ref, snap_file)
            data.update(id=vid, snapshot=snap_ref)
            events.append(data)
            self.total_events += 1
        return events
