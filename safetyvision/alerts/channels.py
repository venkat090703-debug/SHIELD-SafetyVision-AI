"""Alert delivery channels.

Every channel has ``name``, ``enabled`` and ``send(alert) -> str``.
``send`` raises on failure; the manager records the outcome.

* ``LogChannel``      - JSON-lines compliance log (always on)
* ``DashboardChannel``- in-memory feed the dashboard / API polls (always on)
* ``EmailChannel``    - SMTP (on when ``SMTP_HOST`` and ``ALERT_EMAIL_TO``)
* ``SmsChannel``      - Twilio REST API (on when Twilio settings are set)
* ``WebhookChannel``  - JSON POST, e.g. Slack/Teams (``ALERT_WEBHOOK_URL``)
"""

from __future__ import annotations

import json
import smtplib
import threading
from collections import deque
from email.message import EmailMessage
from pathlib import Path

import requests


def format_alert(alert: dict) -> tuple[str, str]:
    """(subject, body) text for an alert dict."""
    subject = (f"[SafetyVision][{alert['severity'].upper()}] "
               f"{alert['title']} - {alert['camera_name']}")
    lines = [
        f"Violation : {alert['title']}",
        f"Severity  : {alert['severity']}",
        f"Camera    : {alert['camera_name']} ({alert['camera_id']})",
        f"Location  : {alert.get('location') or '-'}",
        f"Time      : {alert['time']}",
        f"Details   : {alert['message']}",
    ]
    if alert.get("zone"):
        lines.append(f"Zone      : {alert['zone']}")
    if alert.get("snapshot"):
        lines.append(f"Snapshot  : {alert['snapshot']}")
    return subject, "\n".join(lines)


class LogChannel:
    """Append alerts to ``logs/alerts.jsonl`` for compliance review."""

    name = "log"
    enabled = True

    def __init__(self, log_dir: Path):
        self.path = Path(log_dir) / "alerts.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def send(self, alert: dict) -> str:
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(alert, default=str) + "\n")
        return str(self.path.name)


class DashboardChannel:
    """Keep the latest alerts in memory for UI pop-ups."""

    name = "dashboard"
    enabled = True

    def __init__(self, size: int = 200):
        self.feed: deque = deque(maxlen=size)
        self._lock = threading.Lock()

    def send(self, alert: dict) -> str:
        with self._lock:
            self.feed.appendleft(alert)
        return "queued"

    def latest(self, n: int = 20) -> list[dict]:
        """Newest ``n`` alerts."""
        with self._lock:
            return list(self.feed)[:n]


class EmailChannel:
    """Send alerts by SMTP (TLS)."""

    name = "email"

    def __init__(self, host: str, port: int, user: str, password: str,
                 to: str, sender: str | None = None):
        self.host, self.port = host, port
        self.user, self.password = user, password
        self.to = [a.strip() for a in to.split(",") if a.strip()]
        self.sender = sender or user or "safetyvision@localhost"
        self.enabled = bool(host and self.to)

    def send(self, alert: dict) -> str:
        subject, body = format_alert(alert)
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.to)
        msg.set_content(body)
        snap = alert.get("snapshot_file")
        if snap and Path(snap).exists():
            msg.add_attachment(Path(snap).read_bytes(), maintype="image",
                               subtype="jpeg", filename=Path(snap).name)
        with smtplib.SMTP(self.host, self.port, timeout=15) as smtp:
            smtp.ehlo()
            if self.port != 25:
                smtp.starttls()
            if self.user:
                smtp.login(self.user, self.password)
            smtp.send_message(msg)
        return f"to {len(self.to)} recipient(s)"


class SmsChannel:
    """Send SMS through the Twilio REST API."""

    name = "sms"
    URL = "https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"

    def __init__(self, sid: str, token: str, sender: str, to: str):
        self.sid, self.token, self.sender = sid, token, sender
        self.to = [n.strip() for n in to.split(",") if n.strip()]
        self.enabled = bool(sid and token and sender and self.to)

    def send(self, alert: dict) -> str:
        text = (f"SafetyVision {alert['severity'].upper()}: {alert['title']}"
                f" at {alert['camera_name']} ({alert['time']})")
        for number in self.to:
            resp = requests.post(self.URL.format(sid=self.sid),
                                 data={"From": self.sender, "To": number,
                                       "Body": text[:300]},
                                 auth=(self.sid, self.token), timeout=15)
            resp.raise_for_status()
        return f"to {len(self.to)} number(s)"


class WebhookChannel:
    """POST alerts as JSON (Slack / Teams / custom endpoint)."""

    name = "webhook"

    def __init__(self, url: str):
        self.url = url
        self.enabled = bool(url)

    def send(self, alert: dict) -> str:
        subject, body = format_alert(alert)
        resp = requests.post(self.url, json={"text": f"*{subject}*\n{body}",
                                             "alert": alert}, timeout=10)
        resp.raise_for_status()
        return f"HTTP {resp.status_code}"
