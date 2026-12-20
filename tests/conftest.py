"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from safetyvision.config import Settings  # noqa: E402
from safetyvision.detection.types import Detection  # noqa: E402


class FakeDetector:
    """Stands in for ``SafetyDetector``: returns preset detections."""

    def __init__(self, detections=None):
        self.detections = detections or []
        self.last_latency_ms = 1.0
        self.ppe_classes = ["Hardhat", "Person"]

    def detect(self, frame):
        # fresh copies so the tracker can set track ids
        return [Detection(d.label, d.confidence, d.box, d.source)
                for d in self.detections]


def person(x1, y1, x2, y2, conf=0.9):
    """Person detection helper."""
    return Detection("person", conf, (x1, y1, x2, y2))


def box(label, x1, y1, x2, y2, conf=0.8):
    """Any detection helper."""
    return Detection(label, conf, (x1, y1, x2, y2))


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings pointing every file at a temp folder."""
    cams = tmp_path / "cameras.yaml"
    cams.write_text("cameras: []\n")
    return Settings(
        ppe_model_path=tmp_path / "missing.pt",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        snapshot_dir=tmp_path / "snapshots", log_dir=tmp_path / "logs",
        cameras_file=cams, policy_file=tmp_path / "none.yaml",
        alert_cooldown_s=30.0, smtp_host="", twilio_sid="", webhook_url="",
        api_key="")


@pytest.fixture
def frame() -> np.ndarray:
    """A plain 640x480 test frame."""
    img = np.full((480, 640, 3), 90, np.uint8)
    cv2.rectangle(img, (100, 100), (200, 400), (40, 160, 220), -1)
    return img


@pytest.fixture
def video_file(tmp_path) -> Path:
    """A short synthetic MP4 (20 frames, 320x240)."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             10, (320, 240))
    for i in range(20):
        img = np.full((240, 320, 3), 60, np.uint8)
        cv2.circle(img, (20 + i * 10, 120), 15, (255, 255, 255), -1)
        writer.write(img)
    writer.release()
    return path
