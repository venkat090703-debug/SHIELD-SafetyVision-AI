"""Draw detections, zones and a status bar on frames."""

from __future__ import annotations

import time

import cv2
import numpy as np

from safetyvision.detection import labels as L
from safetyvision.detection.types import Detection
from safetyvision.rules.engine import Violation
from safetyvision.rules.zones import Zone

ZONE_COLORS = {"restricted": (0, 0, 220), "phone_free": (0, 140, 255)}
SEVERITY_COLORS = {"low": (200, 200, 0), "medium": (0, 200, 255),
                   "high": (0, 90, 255), "critical": (0, 0, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX
# Detected but not part of any safety rule -> not drawn (less clutter).
HIDDEN = {L.MASK, L.NO_MASK}


def _label(img, text: str, x: int, y: int, color, scale: float = 0.5):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 3), FONT, scale, (255, 255, 255), 1,
                cv2.LINE_AA)


def draw_zones(img: np.ndarray, zones: list[Zone]) -> None:
    """Semi-transparent zone polygons with their names."""
    if not zones:
        return
    h, w = img.shape[:2]
    overlay = img.copy()
    for zone in zones:
        pts = np.array(zone.pixel_polygon(w, h), np.int32)
        color = ZONE_COLORS.get(zone.kind, (0, 0, 220))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, color, 2)
    cv2.addWeighted(overlay, 0.18, img, 0.82, 0, dst=img)
    for zone in zones:
        x, y = zone.pixel_polygon(w, h)[0]
        _label(img, f"{zone.kind.upper()}: {zone.name}", x + 4, y + 18,
               ZONE_COLORS.get(zone.kind, (0, 0, 220)), 0.45)


def draw_detections(img: np.ndarray, detections: list[Detection],
                    violations: list[Violation]) -> None:
    """Boxes for every detection; people in violation get a red frame."""
    bad_tracks = {v.track_id for v in violations if v.track_id is not None}
    bad_boxes = [v.box for v in violations if v.box is not None]
    for det in detections:
        if det.label in HIDDEN:
            continue
        x1, y1, x2, y2 = (int(v) for v in det.box)
        color = L.COLORS.get(det.label, (200, 200, 200))
        thickness = 2
        if det.label == L.PERSON and (det.track_id in bad_tracks
                                      or det.box in bad_boxes):
            color, thickness = (0, 0, 255), 3
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        text = f"{det.label} {det.confidence:.2f}"
        if det.track_id is not None:
            text = f"#{det.track_id} " + text
        _label(img, text, x1, y1, color, 0.45)
    for vio in violations:
        if vio.box is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in vio.box)
        _label(img, vio.title.upper(), x1, y2 + 16,
               SEVERITY_COLORS.get(vio.severity, (0, 0, 255)), 0.5)


def draw_status(img: np.ndarray, camera_name: str, fps: float,
                n_people: int, n_violations: int) -> None:
    """Top status bar: camera, time, fps, counts."""
    w = img.shape[1]
    cv2.rectangle(img, (0, 0), (w, 26), (25, 25, 25), -1)
    ok = n_violations == 0
    status = "OK" if ok else f"{n_violations} VIOLATION(S)"
    text = (f"{camera_name} | {time.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"{fps:4.1f} FPS | people: {n_people}")
    cv2.putText(img, text, (8, 18), FONT, 0.5, (235, 235, 235), 1,
                cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(status, FONT, 0.55, 2)
    cv2.putText(img, status, (w - tw - 10, 19), FONT, 0.55,
                (80, 220, 80) if ok else (60, 60, 255), 2, cv2.LINE_AA)


def annotate(frame: np.ndarray, detections: list[Detection],
             violations: list[Violation], zones: list[Zone],
             camera_name: str = "", fps: float = 0.0) -> np.ndarray:
    """Return an annotated copy of ``frame``."""
    img = frame.copy()
    draw_zones(img, zones)
    draw_detections(img, detections, violations)
    n_people = sum(1 for d in detections if d.label == L.PERSON)
    draw_status(img, camera_name, fps, n_people, len(violations))
    return img
