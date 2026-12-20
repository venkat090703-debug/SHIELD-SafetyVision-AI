"""Service container: builds the shared objects once.

The FastAPI app, the Streamlit dashboard and the CLI all need the same
things (database, snapshot store, alert manager, detector, policy, camera
manager). ``Services`` wires them together from ``Settings`` so the
modules themselves stay independent of each other.
"""

from __future__ import annotations

import threading

from safetyvision.alerts.manager import AlertManager, build_alert_manager
from safetyvision.cameras import CameraManager
from safetyvision.config import Settings, get_settings
from safetyvision.detection.detector import SafetyDetector, get_detector
from safetyvision.logging_utils import setup_logging
from safetyvision.pipeline import MonitoringPipeline
from safetyvision.rules.policy import load_policy
from safetyvision.rules.zones import CameraConfig, load_cameras
from safetyvision.storage.db import Database, get_database
from safetyvision.storage.snapshots import SnapshotStore
from safetyvision.video.preprocess import Preprocessor


class Services:
    """Lazily created shared services."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        setup_logging(self.settings.log_dir)
        self.db: Database = get_database(self.settings.database_url)
        self.snapshots = SnapshotStore(self.settings.snapshot_dir,
                                       self.settings.s3_bucket,
                                       self.settings.s3_prefix)
        self.alerts: AlertManager = build_alert_manager(self.settings,
                                                        self.db)
        self.policy = load_policy(self.settings.policy_file)
        self._detector: SafetyDetector | None = None
        self.cameras = CameraManager(self.make_pipeline)
        self.sync_cameras_from_file()

    @property
    def detector(self) -> SafetyDetector:
        """Detector (models load on first use - keeps start-up fast)."""
        if self._detector is None:
            self._detector = get_detector(self.settings)
        return self._detector

    def make_pipeline(self, camera: CameraConfig,
                      preprocessor: Preprocessor | None = None
                      ) -> MonitoringPipeline:
        """A pipeline for one camera with the shared services."""
        return MonitoringPipeline(
            camera, self.detector, self.policy, self.db, self.snapshots,
            self.alerts, preprocessor,
            event_cooldown_s=self.settings.alert_cooldown_s)

    def sync_cameras_from_file(self) -> None:
        """Insert cameras from ``config/cameras.yaml`` into the database
        (only ones not there yet, so edits made in the UI are kept)."""
        known = {c["id"] for c in self.db.list_cameras()}
        for cam in load_cameras(self.settings.cameras_file):
            if cam.id not in known:
                self.db.upsert_camera(cam.to_dict())

    def camera_configs(self) -> list[CameraConfig]:
        """All cameras from the database as ``CameraConfig``."""
        return [CameraConfig.from_dict(c) for c in self.db.list_cameras()]

    def camera(self, camera_id: str) -> CameraConfig | None:
        """One camera by id."""
        return next((c for c in self.camera_configs() if c.id == camera_id),
                    None)


_SERVICES: Services | None = None
_LOCK = threading.Lock()


def get_services() -> Services:
    """Process-wide services."""
    global _SERVICES
    with _LOCK:
        if _SERVICES is None:
            _SERVICES = Services()
        return _SERVICES
