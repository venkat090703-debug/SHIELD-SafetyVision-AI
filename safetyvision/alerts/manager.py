"""Alert manager with cooldown (anti-spam).

A violation key (type + camera + person/zone) can raise at most one alert
per ``cooldown_s`` seconds. Severe violations can also be escalated to the
"external" channels (email / SMS / webhook) only, while every alert goes
to the dashboard and the compliance log. External sends run in a small
thread pool so a slow SMTP server never stalls video processing.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from safetyvision.alerts.channels import (
    DashboardChannel,
    EmailChannel,
    LogChannel,
    SmsChannel,
    WebhookChannel,
)
from safetyvision.logging_utils import get_logger

log = get_logger(__name__)

SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class CooldownGate:
    """Remembers when each key last fired."""

    def __init__(self, cooldown_s: float):
        self.cooldown_s = cooldown_s
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        """True (and start the cooldown) if ``key`` may fire now."""
        now = time.time() if now is None else now
        with self._lock:
            last = self._last.get(key)
            if last is not None and now - last < self.cooldown_s:
                return False
            self._last[key] = now
            # keep the dict small on long runs
            if len(self._last) > 5000:
                cutoff = now - self.cooldown_s
                self._last = {k: v for k, v in self._last.items()
                              if v >= cutoff}
            return True


class AlertManager:
    """Fans alerts out to channels, with cooldown and logging."""

    def __init__(self, channels: list, cooldown_s: float = 30.0,
                 external_min_severity: str = "high", db=None,
                 async_external: bool = True):
        self.channels = [c for c in channels if getattr(c, "enabled", False)]
        self.gate = CooldownGate(cooldown_s)
        self.external_min = SEVERITY_RANK.get(external_min_severity, 2)
        self.db = db
        self._pool = ThreadPoolExecutor(max_workers=2,
                                        thread_name_prefix="alert") \
            if async_external else None
        self.dashboard = next((c for c in self.channels
                               if isinstance(c, DashboardChannel)), None)

    @property
    def channel_names(self) -> list[str]:
        """Names of active channels."""
        return [c.name for c in self.channels]

    def notify(self, violation: dict, camera: dict,
               violation_id: int | None = None,
               snapshot: str | None = None,
               snapshot_file: str | None = None) -> bool:
        """Send an alert for a stored violation unless it is cooling down.

        Returns True if the alert was sent (or queued).
        """
        key = f"{camera.get('id')}:{violation.get('key') or violation['type']}"
        if not self.gate.allow(key, violation.get("timestamp")):
            return False
        alert = {
            "violation_id": violation_id,
            "type": violation["type"], "title": violation["title"],
            "severity": violation["severity"],
            "message": violation["message"],
            "camera_id": camera.get("id"),
            "camera_name": camera.get("name", camera.get("id")),
            "location": camera.get("location", ""),
            "zone": violation.get("zone"),
            "time": datetime.fromtimestamp(
                violation.get("timestamp") or time.time()
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "snapshot": snapshot, "snapshot_file": snapshot_file,
        }
        external = SEVERITY_RANK.get(alert["severity"], 0) >= self.external_min
        for channel in self.channels:
            is_external = channel.name in (EmailChannel.name, SmsChannel.name,
                                           WebhookChannel.name)
            if is_external and not external:
                continue
            if is_external and self._pool is not None:
                self._pool.submit(self._deliver, channel, alert, violation_id)
            else:
                self._deliver(channel, alert, violation_id)
        return True

    def _deliver(self, channel, alert: dict, violation_id) -> None:
        try:
            detail = channel.send(alert)
            status = "sent"
        except Exception as exc:     # keep running whatever a channel does
            detail, status = str(exc), "failed"
            log.error("Alert via %s failed: %s", channel.name, exc)
        if self.db is not None:
            try:
                self.db.add_alert(violation_id, channel.name, status, detail)
            except Exception as exc:
                log.error("Could not log alert: %s", exc)

    def shutdown(self) -> None:
        """Wait for queued external alerts."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)


def build_alert_manager(settings, db=None) -> AlertManager:
    """Alert manager with every channel the settings allow."""
    channels = [
        DashboardChannel(),
        LogChannel(settings.log_dir),
        EmailChannel(settings.smtp_host, settings.smtp_port,
                     settings.smtp_user, settings.smtp_password,
                     settings.alert_email_to),
        SmsChannel(settings.twilio_sid, settings.twilio_token,
                   settings.twilio_from, settings.alert_sms_to),
        WebhookChannel(settings.webhook_url),
    ]
    manager = AlertManager(channels, cooldown_s=settings.alert_cooldown_s,
                           db=db)
    log.info("Alert channels active: %s", ", ".join(manager.channel_names))
    return manager
