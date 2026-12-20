"""YOLO detector wrapper.

Two Ultralytics models can run on each frame:

1. the **PPE model** - our fine-tuned YOLOv8 (helmet / vest / person ...),
2. an optional **COCO model** - stock YOLOv8n, used for ``cell phone`` (no
   PPE dataset labels phones) and as a second opinion on ``person``.

Both outputs are mapped to canonical labels and merged; duplicate person
boxes from the two models are removed with IoU matching.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from safetyvision.detection import labels as L
from safetyvision.detection.types import Detection, iou
from safetyvision.logging_utils import get_logger

log = get_logger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a YOLO weight file cannot be loaded."""


def load_yolo(weights: str | Path):
    """Load an Ultralytics YOLO model.

    Raises:
        ModelLoadError: with a readable message if loading fails.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise ModelLoadError("ultralytics is not installed.") from exc
    weights = str(weights)
    if weights.endswith(".pt") and ("/" in weights or "\\" in weights) \
            and not Path(weights).exists():
        raise ModelLoadError(f"Model file not found: {weights}")
    try:
        return YOLO(weights)
    except Exception as exc:  # ultralytics raises many types
        raise ModelLoadError(f"Could not load model {weights}: {exc}") from exc


def results_to_detections(result, source: str,
                          keep: set[str] | None = None) -> list[Detection]:
    """Convert one Ultralytics ``Results`` object to ``Detection`` list.

    Args:
        result: ``model.predict(...)[0]``.
        source: tag stored on each detection ("ppe" / "coco").
        keep: canonical labels to keep (``None`` keeps all known ones).
    """
    names = result.names
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    out: list[Detection] = []
    for box, conf, cls in zip(xyxy, confs, classes):
        label = L.canonical_label(names[int(cls)])
        if label is None or (keep is not None and label not in keep):
            continue
        out.append(Detection(label, float(conf),
                             tuple(float(v) for v in box), source))
    return out


def merge_people(primary: list[Detection], extra: list[Detection],
                 iou_thr: float = 0.5) -> list[Detection]:
    """Add ``extra`` person boxes that do not duplicate a ``primary`` one."""
    merged = list(primary)
    people = [d for d in primary if d.label == L.PERSON]
    for det in extra:
        if det.label != L.PERSON:
            merged.append(det)
            continue
        if all(iou(det.box, p.box) < iou_thr for p in people):
            merged.append(det)
            people.append(det)
    return merged


class SafetyDetector:
    """Runs the PPE model (and optionally the COCO model) on frames."""

    COCO_KEEP = {L.PERSON, L.PHONE}

    def __init__(self, ppe_weights: str | Path | None,
                 coco_weights: str | Path | None = "yolov8n.pt",
                 conf: float = 0.35, iou_thr: float = 0.5,
                 img_size: int = 640, device: str = "cpu",
                 phone_conf: float = 0.30):
        self.conf = conf
        self.iou_thr = iou_thr
        self.img_size = img_size
        self.device = device
        self.phone_conf = phone_conf
        self._lock = threading.Lock()   # models are shared across threads
        self.ppe_model = None
        self.coco_model = None
        if ppe_weights:
            self.ppe_model = load_yolo(ppe_weights)
        if coco_weights:
            try:
                self.coco_model = load_yolo(coco_weights)
            except ModelLoadError as exc:
                if self.ppe_model is None:
                    raise
                log.warning("COCO model disabled: %s", exc)
        if self.ppe_model is None and self.coco_model is None:
            raise ModelLoadError("No detection model could be loaded.")
        self.last_latency_ms = 0.0

    @property
    def ppe_classes(self) -> list[str]:
        """Class names of the PPE model (empty if it is not loaded)."""
        if self.ppe_model is None:
            return []
        return list(self.ppe_model.names.values())

    def _predict(self, model, frame: np.ndarray, conf: float):
        return model.predict(frame, conf=conf, iou=self.iou_thr,
                             imgsz=self.img_size, device=self.device,
                             verbose=False)[0]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect objects in one BGR frame."""
        start = time.perf_counter()
        detections: list[Detection] = []
        with self._lock:
            if self.ppe_model is not None:
                detections = results_to_detections(
                    self._predict(self.ppe_model, frame, self.conf), "ppe")
            if self.coco_model is not None:
                coco = results_to_detections(
                    self._predict(self.coco_model, frame,
                                  min(self.conf, self.phone_conf)),
                    "coco", keep=self.COCO_KEEP)
                # People need the normal threshold; phones are small and
                # get a slightly lower one.
                coco = [d for d in coco if d.label == L.PHONE
                        or d.confidence >= self.conf]
                detections = merge_people(detections, coco)
        self.last_latency_ms = (time.perf_counter() - start) * 1000
        return detections


_DETECTOR: SafetyDetector | None = None
_DETECTOR_LOCK = threading.Lock()


def get_detector(settings=None) -> SafetyDetector:
    """Process-wide detector built from settings (loaded once)."""
    global _DETECTOR
    with _DETECTOR_LOCK:
        if _DETECTOR is None:
            from safetyvision.config import get_settings
            s = settings or get_settings()
            ppe = s.ppe_model_path if Path(s.ppe_model_path).exists() else None
            if ppe is None:
                log.warning("PPE model %s missing - running COCO only.",
                            s.ppe_model_path)
            coco = None
            if s.use_coco_model:
                coco = s.coco_model_path
                if not Path(coco).exists():
                    # Bare name -> Ultralytics downloads the weights.
                    coco = Path(coco).name
            _DETECTOR = SafetyDetector(
                ppe, coco,
                conf=s.conf_threshold, iou_thr=s.iou_threshold,
                img_size=s.img_size, device=s.device)
        return _DETECTOR
