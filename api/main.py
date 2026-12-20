"""SafetyVision REST API (FastAPI).

Run::

    uvicorn api.main:app --host 0.0.0.0 --port 8000

Interactive docs at ``/docs``. If ``API_KEY`` is set, every endpoint except
``/health`` needs the header ``X-API-Key``.

Endpoints
---------
GET    /health                         liveness + model/db info
GET    /cameras                        cameras with live status
POST   /cameras                        add / update a camera
DELETE /cameras/{id}                   remove a camera
POST   /cameras/{id}/start | /stop     start / stop monitoring
GET    /cameras/{id}/status            live status of a camera
GET    /cameras/{id}/stream            MJPEG live stream (annotated)
GET    /cameras/{id}/frame             newest annotated frame (JPEG)
POST   /detect/image                   detect + rules on an uploaded image
GET    /violations                     filtered history
POST   /violations/{id}/ack            mark reviewed
GET    /violations/export.csv          CSV export for audits
GET    /stats                          counts by type / camera / severity
GET    /alerts                         alert delivery log
GET    /alerts/live                    newest dashboard alerts
GET    /snapshots/{id}                 snapshot image of a violation
GET    /policy                         active safety policy
"""

from __future__ import annotations

import base64
import csv
import io
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from safetyvision import __version__
from safetyvision.detection.detector import ModelLoadError
from safetyvision.rules.policy import SEVERITIES, VIOLATION_TYPES
from safetyvision.rules.zones import CameraConfig
from safetyvision.services import Services, get_services
from safetyvision.video.ingest import SourceError

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Stop cameras and flush alerts on shutdown."""
    yield
    from safetyvision import services as services_module
    svc = services_module._SERVICES
    if svc is not None:   # pragma: no cover - runtime only
        svc.cameras.stop_all()
        svc.alerts.shutdown()


app = FastAPI(title="SafetyVision AI API", version=__version__,
              description="Real-time vision safety monitoring backend.",
              lifespan=lifespan)


# --------------------------------------------------------------------------
# dependencies
# --------------------------------------------------------------------------
def services() -> Services:
    """Shared services (overridden in tests)."""
    return get_services()


def require_key(x_api_key: str | None = Header(default=None),
                svc: Services = Depends(services)) -> None:
    """Simple API-key check when ``API_KEY`` is configured."""
    expected = svc.settings.api_key
    if expected and x_api_key != expected:
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


Auth = Depends(require_key)


# --------------------------------------------------------------------------
# schemas
# --------------------------------------------------------------------------
class ZoneIn(BaseModel):
    """Zone polygon in normalised coordinates."""

    name: str
    kind: str = "restricted"
    polygon: list[list[float]] = Field(min_length=3)


class CameraIn(BaseModel):
    """Camera create / update body."""

    id: str = Field(min_length=1, max_length=64, pattern=r"^[\w\-]+$")
    name: str
    source: str
    location: str = ""
    enabled: bool = True
    zones: list[ZoneIn] = []
    rules: list[str] | None = None


# --------------------------------------------------------------------------
# health
# --------------------------------------------------------------------------
@app.get("/health")
def health(svc: Services = Depends(services)) -> dict:
    """Liveness probe (also used by Docker / load balancers)."""
    loaded = svc._detector is not None
    return {"status": "ok", "version": __version__,
            "model_loaded": loaded,
            "ppe_model": str(svc.settings.ppe_model_path.name),
            "database": svc.db.url.split("://")[0],
            "alert_channels": svc.alerts.channel_names,
            "cameras_running": len(svc.cameras.workers)}


# --------------------------------------------------------------------------
# cameras
# --------------------------------------------------------------------------
@app.get("/cameras", dependencies=[Auth])
def list_cameras(svc: Services = Depends(services)) -> list[dict]:
    """Configured cameras with their live status."""
    status = {s["camera_id"]: s for s in svc.cameras.statuses()}
    return [{**c, "status": status.get(c["id"], {"running": False})}
            for c in svc.db.list_cameras()]


@app.post("/cameras", dependencies=[Auth], status_code=201)
def upsert_camera(body: CameraIn, svc: Services = Depends(services)) -> dict:
    """Add or update a camera (validates zones and rule names)."""
    try:
        cam = CameraConfig.from_dict(body.model_dump())
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc
    for rule in cam.rules or []:
        if rule not in VIOLATION_TYPES:
            raise HTTPException(422, f"Unknown rule '{rule}'.")
    svc.db.upsert_camera(cam.to_dict())
    return cam.to_dict()


@app.delete("/cameras/{camera_id}", dependencies=[Auth])
def delete_camera(camera_id: str, svc: Services = Depends(services)) -> dict:
    """Stop and remove a camera (its history is kept)."""
    svc.cameras.stop(camera_id)
    if not svc.db.delete_camera(camera_id):
        raise HTTPException(404, "Camera not found.")
    return {"deleted": camera_id}


def _camera_or_404(svc: Services, camera_id: str) -> CameraConfig:
    cam = svc.camera(camera_id)
    if cam is None:
        raise HTTPException(404, "Camera not found.")
    return cam


@app.post("/cameras/{camera_id}/start", dependencies=[Auth])
def start_camera(camera_id: str, svc: Services = Depends(services)) -> dict:
    """Validate the source and start monitoring."""
    cam = _camera_or_404(svc, camera_id)
    try:
        worker = svc.cameras.start(cam)
    except SourceError as exc:
        raise HTTPException(400, f"Source problem: {exc}") from exc
    except ModelLoadError as exc:
        raise HTTPException(503, f"Model problem: {exc}") from exc
    info = worker.reader.info
    return {"started": camera_id, "width": info.width,
            "height": info.height, "fps": info.fps, "kind": info.kind}


@app.post("/cameras/{camera_id}/stop", dependencies=[Auth])
def stop_camera(camera_id: str, svc: Services = Depends(services)) -> dict:
    """Stop monitoring a camera."""
    return {"stopped": svc.cameras.stop(camera_id)}


@app.get("/cameras/{camera_id}/status", dependencies=[Auth])
def camera_status(camera_id: str, svc: Services = Depends(services)) -> dict:
    """Live status (fps, latency, current detections and violations)."""
    worker = svc.cameras.get(camera_id)
    if worker is None:
        return {"camera_id": camera_id, "running": False}
    return worker.status()


@app.get("/cameras/{camera_id}/frame", dependencies=[Auth])
def camera_frame(camera_id: str, svc: Services = Depends(services)):
    """Newest annotated frame as JPEG."""
    worker = svc.cameras.get(camera_id)
    jpeg = worker.latest_jpeg() if worker else None
    if jpeg is None:
        raise HTTPException(404, "No frame yet (is the camera started?).")
    return Response(jpeg, media_type="image/jpeg")


@app.get("/cameras/{camera_id}/stream", dependencies=[Auth])
def camera_stream(camera_id: str, svc: Services = Depends(services)):
    """Multipart MJPEG stream - open it in a browser or an <img> tag."""
    worker = svc.cameras.get(camera_id)
    if worker is None:
        raise HTTPException(404, "Camera is not running.")

    def frames():
        last = None
        while worker.running:
            jpeg = worker.latest_jpeg()
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + jpeg + b"\r\n")
            time.sleep(0.04)

    return StreamingResponse(
        frames(), media_type="multipart/x-mixed-replace; boundary=frame")


# --------------------------------------------------------------------------
# single image detection
# --------------------------------------------------------------------------
def decode_image(data: bytes) -> np.ndarray:
    """Bytes -> BGR image, or HTTP 400."""
    if not data:
        raise HTTPException(400, "Empty upload.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image larger than 15 MB.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "File is not a readable image.")
    return image


@app.post("/detect/image", dependencies=[Auth])
async def detect_image(file: UploadFile = File(...),
                       camera_id: str = Form("upload"),
                       record: bool = Form(False),
                       return_image: bool = Form(True),
                       svc: Services = Depends(services)) -> dict:
    """Run detection + safety rules on one uploaded image."""
    image = decode_image(await file.read())
    cam = svc.camera(camera_id) or CameraConfig(camera_id, camera_id,
                                                "upload")
    try:
        pipeline = svc.make_pipeline(cam)
    except ModelLoadError as exc:
        raise HTTPException(503, f"Model problem: {exc}") from exc
    result = pipeline.process(image, debounce=False, record=record)
    out = {"camera_id": cam.id, "width": image.shape[1],
           "height": image.shape[0],
           "detections": [d.to_dict() for d in result.detections],
           **result.summary()}
    if return_image:
        ok, buf = cv2.imencode(".jpg", result.annotated)
        if ok:
            out["annotated_jpeg_base64"] = base64.b64encode(
                buf.tobytes()).decode()
    return out


# --------------------------------------------------------------------------
# violations, stats, alerts
# --------------------------------------------------------------------------
def _since(hours: float | None) -> datetime | None:
    if hours is None:
        return None
    return datetime.now(timezone.utc) - timedelta(hours=hours)


@app.get("/violations", dependencies=[Auth])
def violations(camera_id: str | None = None,
               type: str | None = Query(None, description="violation type"),
               severity: str | None = None,
               hours: float | None = Query(None, gt=0),
               limit: int = Query(100, ge=1, le=5000),
               offset: int = Query(0, ge=0),
               svc: Services = Depends(services)) -> list[dict]:
    """Violation history, newest first."""
    if type and type not in VIOLATION_TYPES:
        raise HTTPException(422, f"type must be one of {VIOLATION_TYPES}")
    if severity and severity not in SEVERITIES:
        raise HTTPException(422, f"severity must be one of {SEVERITIES}")
    return svc.db.query_violations(camera_id, type, severity, _since(hours),
                                   limit=limit, offset=offset)


@app.get("/violations/export.csv", dependencies=[Auth])
def export_violations(hours: float | None = Query(None, gt=0),
                      svc: Services = Depends(services)):
    """All matching violations as CSV (audit trail)."""
    rows = svc.db.query_violations(since=_since(hours), limit=100_000)
    buf = io.StringIO()
    fields = ["id", "created_at", "camera_id", "type", "severity",
              "message", "confidence", "track_id", "zone", "snapshot",
              "acknowledged"]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return Response(buf.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": "attachment; filename=violations.csv"})


@app.post("/violations/{violation_id}/ack", dependencies=[Auth])
def acknowledge(violation_id: int, svc: Services = Depends(services)) -> dict:
    """Mark a violation as reviewed by a supervisor."""
    if not svc.db.acknowledge(violation_id):
        raise HTTPException(404, "Violation not found.")
    return {"acknowledged": violation_id}


@app.get("/stats", dependencies=[Auth])
def stats(hours: float = Query(168, gt=0),
          svc: Services = Depends(services)) -> dict:
    """Counts by type / camera / severity for the last ``hours``."""
    return svc.db.stats(_since(hours))


@app.get("/alerts", dependencies=[Auth])
def alerts(limit: int = Query(100, ge=1, le=1000),
           svc: Services = Depends(services)) -> list[dict]:
    """Alert delivery log (channel, status, detail)."""
    return svc.db.recent_alerts(limit)


@app.get("/alerts/live", dependencies=[Auth])
def live_alerts(limit: int = Query(20, ge=1, le=200),
                svc: Services = Depends(services)) -> list[dict]:
    """Newest alerts from the in-memory dashboard feed."""
    feed = svc.alerts.dashboard
    return feed.latest(limit) if feed else []


@app.get("/snapshots/{violation_id}", dependencies=[Auth])
def snapshot(violation_id: int, svc: Services = Depends(services)):
    """Snapshot image stored with a violation."""
    row = svc.db.get_violation(violation_id)
    if not row or not row["snapshot"]:
        raise HTTPException(404, "No snapshot for this violation.")
    path = svc.snapshots.resolve(row["snapshot"])
    if path is None:
        raise HTTPException(404, f"Snapshot stored remotely: "
                                 f"{row['snapshot']}")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/policy", dependencies=[Auth])
def policy(svc: Services = Depends(services)) -> dict:
    """The active safety policy."""
    return svc.policy
