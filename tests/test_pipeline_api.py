"""End-to-end pipeline and REST API with a fake detector."""

import time

import cv2
import pytest
from fastapi.testclient import TestClient

from api import main as api
from safetyvision.alerts.channels import DashboardChannel
from safetyvision.alerts.manager import AlertManager
from safetyvision.cameras import CameraWorker
from safetyvision.pipeline import MonitoringPipeline
from safetyvision.rules.policy import load_policy
from safetyvision.rules.zones import CameraConfig, Zone
from safetyvision.services import Services
from safetyvision.storage.db import Database
from safetyvision.storage.snapshots import SnapshotStore
from tests.conftest import FakeDetector, box, person

UNSAFE = [person(100, 100, 220, 420), box("no_helmet", 130, 100, 180, 150),
          box("phone", 160, 220, 180, 250)]


def make_pipeline(tmp_path, detections, zones=None):
    db = Database(f"sqlite:///{(tmp_path / 'p.db').as_posix()}")
    cam = CameraConfig("cam", "Gate", "0", zones=zones or [])
    alerts = AlertManager([DashboardChannel()], cooldown_s=30, db=db,
                          async_external=False)
    pipe = MonitoringPipeline(cam, FakeDetector(detections), load_policy(),
                              db, SnapshotStore(tmp_path / "snaps"), alerts,
                              event_cooldown_s=30)
    return pipe, db, alerts


def test_pipeline_records_each_event_once(tmp_path, frame):
    pipe, db, alerts = make_pipeline(tmp_path, UNSAFE)
    first = pipe.process(frame, timestamp=1.0)
    assert first.violations == []                    # debounce
    second = pipe.process(frame, timestamp=1.2)
    kinds = sorted(v.type for v in second.violations)
    assert kinds == ["no_helmet", "phone_usage"]
    assert len(second.new_events) == 2
    third = pipe.process(frame, timestamp=1.4)
    assert len(third.violations) == 2 and third.new_events == []
    rows = db.query_violations()
    assert len(rows) == 2 and all(r["snapshot"] for r in rows)
    assert len(alerts.dashboard.latest()) == 2
    assert second.annotated.shape == frame.shape
    assert second.summary()["detections"]["person"] == 1


def test_pipeline_preview_mode_records_nothing(tmp_path, frame):
    pipe, db, _ = make_pipeline(tmp_path, UNSAFE)
    out = pipe.process(frame, debounce=False, record=False)
    assert len(out.violations) == 2
    assert db.query_violations() == []


def test_camera_worker_processes_video(tmp_path, video_file):
    pipe, _, _ = make_pipeline(tmp_path, UNSAFE)
    pipe.camera.source = str(video_file)
    worker = CameraWorker(pipe, loop_file=True, max_fps=50)
    worker.start()
    deadline = time.time() + 10
    while worker.latest_jpeg() is None and time.time() < deadline:
        time.sleep(0.05)
    status = worker.status()
    worker.stop()
    assert worker.latest_jpeg() is not None
    assert status["frames"] >= 1 and not worker.running


# ---------------------------------------------------------------- API
@pytest.fixture
def client(settings, video_file):
    svc = Services(settings)
    svc._detector = FakeDetector(UNSAFE)
    svc.db.upsert_camera(CameraConfig(
        "cam1", "Gate", str(video_file),
        zones=[Zone("Pit", "restricted",
                    [(0.5, 0.5), (1, 0.5), (1, 1), (0.5, 1)])]).to_dict())
    api.app.dependency_overrides[api.services] = lambda: svc
    with TestClient(api.app) as test_client:
        test_client.svc = svc
        yield test_client
    svc.cameras.stop_all()
    api.app.dependency_overrides.clear()


def _jpeg(frame) -> bytes:
    return cv2.imencode(".jpg", frame)[1].tobytes()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "sqlite"


def test_detect_image_and_history(client, frame):
    resp = client.post("/detect/image",
                       files={"file": ("f.jpg", _jpeg(frame), "image/jpeg")},
                       data={"record": "true", "camera_id": "cam1"})
    assert resp.status_code == 200
    body = resp.json()
    assert {v["type"] for v in body["violations"]} == {"no_helmet",
                                                         "phone_usage"}
    assert body["annotated_jpeg_base64"]
    rows = client.get("/violations").json()
    assert len(rows) == 2
    assert client.get("/violations", params={"type": "no_helmet"}).json()
    assert client.get("/violations",
                      params={"type": "bogus"}).status_code == 422
    vid = rows[0]["id"]
    assert client.get(f"/snapshots/{vid}").status_code == 200
    assert client.post(f"/violations/{vid}/ack").status_code == 200
    assert client.post("/violations/9999/ack").status_code == 404
    stats = client.get("/stats").json()
    assert stats["total"] == 2 and stats["open"] == 1
    csv_text = client.get("/violations/export.csv").text
    assert csv_text.splitlines()[0].startswith("id,created_at")
    assert len(client.get("/alerts").json()) >= 2
    assert len(client.get("/alerts/live").json()) == 2


def test_detect_rejects_bad_upload(client):
    resp = client.post("/detect/image",
                       files={"file": ("x.jpg", b"not an image",
                                       "image/jpeg")})
    assert resp.status_code == 400


def test_camera_crud_and_validation(client):
    good = {"id": "cam2", "name": "Dock", "source": "0",
            "zones": [{"name": "Z", "kind": "phone_free",
                       "polygon": [[0, 0], [1, 0], [1, 1]]}]}
    assert client.post("/cameras", json=good).status_code == 201
    bad_zone = {**good, "zones": [{"name": "Z", "kind": "lava",
                                   "polygon": [[0, 0], [1, 0], [1, 1]]}]}
    assert client.post("/cameras", json=bad_zone).status_code == 422
    assert client.post("/cameras", json={**good, "rules": ["fly"]}
                       ).status_code == 422
    assert client.post("/cameras", json={**good, "id": "bad id!"}
                       ).status_code == 422
    ids = [c["id"] for c in client.get("/cameras").json()]
    assert ids == ["cam1", "cam2"]
    assert client.delete("/cameras/cam2").status_code == 200
    assert client.delete("/cameras/cam2").status_code == 404


def test_camera_start_frame_stop(client):
    resp = client.post("/cameras/cam1/start")
    assert resp.status_code == 200 and resp.json()["width"] == 320
    deadline = time.time() + 10
    status = {}
    while time.time() < deadline:
        status = client.get("/cameras/cam1/status").json()
        if status.get("frames", 0) >= 3:
            break
        time.sleep(0.1)
    assert status["running"] and status["frames"] >= 3
    frame = client.get("/cameras/cam1/frame")
    assert frame.status_code == 200 and frame.content[:2] == b"\xff\xd8"
    assert client.post("/cameras/cam1/stop").json() == {"stopped": True}
    assert client.get("/cameras/cam1/frame").status_code == 404


def test_camera_start_errors(client):
    client.post("/cameras", json={"id": "broken", "name": "B",
                                  "source": "missing.mp4"})
    assert client.post("/cameras/broken/start").status_code == 400
    assert client.post("/cameras/nope/start").status_code == 404


def test_api_key_required_when_set(client, settings):
    client.svc.settings.api_key = "secret"
    assert client.get("/violations").status_code == 401
    assert client.get("/violations",
                      headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200
