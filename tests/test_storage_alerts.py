"""Database, snapshots, alert channels and cooldown."""

import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from safetyvision.alerts.channels import (
    DashboardChannel,
    EmailChannel,
    LogChannel,
    SmsChannel,
    WebhookChannel,
    format_alert,
)
from safetyvision.alerts.manager import AlertManager, CooldownGate
from safetyvision.storage.db import Database
from safetyvision.storage.snapshots import SnapshotStore


def violation(vtype="no_helmet", camera="cam", sev="high", ts=None):
    return {"type": vtype, "title": "No helmet", "severity": sev,
            "message": "Worker without helmet", "camera_id": camera,
            "confidence": 0.8, "box": [1, 2, 3, 4], "track_id": 3,
            "zone": None, "timestamp": ts or time.time(),
            "key": f"{vtype}:t3"}


def test_database_crud_and_stats(tmp_path):
    db = Database(f"sqlite:///{(tmp_path / 'a.db').as_posix()}")
    db.upsert_camera({"id": "cam", "name": "Gate", "source": "0",
                      "zones": [], "rules": None})
    db.upsert_camera({"id": "cam", "name": "Gate 2", "source": "1"})
    assert [c["name"] for c in db.list_cameras()] == ["Gate 2"]

    vid = db.add_violation(violation(), "snapshots/x.jpg")
    db.add_violation(violation("no_vest", "cam2", "medium"))
    old = time.time() - 10 * 86400
    db.add_violation(violation("running", ts=old))

    assert len(db.query_violations()) == 3
    assert len(db.query_violations(camera_id="cam2")) == 1
    assert len(db.query_violations(vtype="no_helmet")) == 1
    recent = db.query_violations(
        since=datetime.now(timezone.utc) - timedelta(days=1))
    assert len(recent) == 2
    assert db.get_violation(vid)["snapshot"] == "snapshots/x.jpg"

    stats = db.stats()
    assert stats["total"] == 2 and stats["open"] == 2
    assert stats["by_type"] == {"no_helmet": 1, "no_vest": 1}
    assert db.acknowledge(vid) and not db.acknowledge(9999)
    assert db.stats()["open"] == 1

    db.add_alert(vid, "email", "sent", "ok")
    assert db.recent_alerts()[0]["channel"] == "email"
    assert db.delete_camera("cam") and not db.delete_camera("cam")
    db.clear()
    assert db.query_violations() == []


def test_snapshot_store_saves_and_blocks_traversal(tmp_path):
    store = SnapshotStore(tmp_path / "snapshots")
    ref = store.save(np.zeros((40, 40, 3), np.uint8), "cam", "no_helmet")
    path = store.resolve(ref)
    assert path is not None and path.exists()
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    assert store.resolve("secret.txt") is None
    assert store.resolve("snapshots/../secret.txt") is None
    assert store.resolve("s3://bucket/key.jpg") is None


def test_cooldown_gate():
    gate = CooldownGate(10)
    assert gate.allow("a", 0)
    assert not gate.allow("a", 5)
    assert gate.allow("b", 5)
    assert gate.allow("a", 11)


class RecordingChannel:
    def __init__(self, name="email", fail=False):
        self.name, self.enabled, self.fail = name, True, fail
        self.sent = []

    def send(self, alert):
        if self.fail:
            raise RuntimeError("smtp down")
        self.sent.append(alert)
        return "ok"


def test_alert_manager_cooldown_and_severity(tmp_path):
    db = Database(f"sqlite:///{(tmp_path / 'b.db').as_posix()}")
    dash = DashboardChannel()
    email = RecordingChannel("email")
    broken = RecordingChannel("sms", fail=True)
    manager = AlertManager([dash, email, broken], cooldown_s=60, db=db,
                           async_external=False)
    cam = {"id": "cam", "name": "Gate", "location": "Site"}
    assert manager.notify(violation(ts=100), cam, 1)
    assert not manager.notify(violation(ts=110), cam, 1)     # cooling down
    assert manager.notify(violation("no_vest", sev="medium", ts=110),
                          cam, 2)
    assert len(dash.latest()) == 2
    assert len(email.sent) == 1          # medium is not sent externally
    statuses = {(a["channel"], a["status"]) for a in db.recent_alerts()}
    assert ("sms", "failed") in statuses and ("email", "sent") in statuses


def test_disabled_channels_without_config(tmp_path):
    assert not EmailChannel("", 587, "", "", "").enabled
    assert not SmsChannel("", "", "", "").enabled
    assert not WebhookChannel("").enabled
    assert EmailChannel("smtp.x", 587, "u", "p", "a@b.c, d@e.f").to == \
        ["a@b.c", "d@e.f"]


def test_log_channel_writes_jsonl(tmp_path):
    channel = LogChannel(tmp_path)
    channel.send({"a": 1})
    line = (tmp_path / "alerts.jsonl").read_text().strip()
    assert json.loads(line) == {"a": 1}


def test_format_alert_text():
    subject, body = format_alert({
        "severity": "high", "title": "No helmet", "camera_name": "Gate",
        "camera_id": "cam", "time": "2026-12-20 10:00:00",
        "message": "m", "zone": "Pit", "location": "Site"})
    assert "[HIGH]" in subject and "Zone      : Pit" in body
