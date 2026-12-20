"""Database layer (SQLAlchemy 2).

The same models run on **SQLite** (default, zero set-up) and
**PostgreSQL** (set ``DATABASE_URL=postgresql+psycopg2://user:pw@host/db``).

Schema (built for audit and analytics):

* ``cameras``     - one row per camera (id, name, source, location, zones)
* ``violations``  - every confirmed violation, with time, camera, type,
                    severity, box, track id, zone and snapshot location
* ``alerts``      - every alert delivery attempt per channel and its result
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)


def utcnow() -> datetime:
    """Timezone-aware UTC now."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base."""


class Camera(Base):
    """A monitored camera."""

    __tablename__ = "cameras"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    source: Mapped[str] = mapped_column(String(512))
    location: Mapped[str] = mapped_column(String(128), default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    zones: Mapped[list] = mapped_column(JSON, default=list)
    rules: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow)


class ViolationRecord(Base):
    """One confirmed safety violation."""

    __tablename__ = "violations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True,
                                    autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(64), index=True)
    type: Mapped[str] = mapped_column(String(48), index=True)
    severity: Mapped[str] = mapped_column(String(16), index=True)
    message: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    bbox: Mapped[list | None] = mapped_column(JSON, nullable=True)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    zone: Mapped[str | None] = mapped_column(String(128), nullable=True)
    snapshot: Mapped[str | None] = mapped_column(String(512), nullable=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True)
    alerts: Mapped[list["AlertRecord"]] = relationship(
        back_populates="violation", cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        """JSON-friendly dict."""
        return {"id": self.id, "camera_id": self.camera_id,
                "type": self.type, "severity": self.severity,
                "message": self.message, "confidence": self.confidence,
                "bbox": self.bbox, "track_id": self.track_id,
                "zone": self.zone, "snapshot": self.snapshot,
                "acknowledged": self.acknowledged,
                "created_at": _iso(self.created_at)}


class AlertRecord(Base):
    """One alert delivery attempt."""

    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True,
                                    autoincrement=True)
    violation_id: Mapped[int | None] = mapped_column(
        ForeignKey("violations.id"), nullable=True, index=True)
    channel: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))   # sent|skipped|failed
    detail: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True)
    violation: Mapped[ViolationRecord | None] = relationship(
        back_populates="alerts")

    def to_dict(self) -> dict:
        """JSON-friendly dict."""
        return {"id": self.id, "violation_id": self.violation_id,
                "channel": self.channel, "status": self.status,
                "detail": self.detail, "created_at": _iso(self.created_at)}


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:          # SQLite drops tz info
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


class Database:
    """Thin repository around a SQLAlchemy engine."""

    def __init__(self, url: str):
        kwargs: dict = {"future": True, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            # Several threads (camera workers, API) share the database.
            kwargs["connect_args"] = {"check_same_thread": False,
                                      "timeout": 30}
        self.url = url
        self.engine = create_engine(url, **kwargs)
        self._Session = sessionmaker(self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)
        self._write_lock = threading.Lock()   # serialise SQLite writes

    @contextmanager
    def session(self):
        """Transactional session scope."""
        sess = self._Session()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    # ----------------------------- cameras -----------------------------
    def upsert_camera(self, cam: dict) -> None:
        """Insert or update a camera from a ``CameraConfig.to_dict()``."""
        with self._write_lock, self.session() as s:
            row = s.get(Camera, cam["id"]) or Camera(id=cam["id"])
            row.name = cam.get("name", cam["id"])
            row.source = str(cam.get("source", ""))
            row.location = cam.get("location", "")
            row.enabled = bool(cam.get("enabled", True))
            row.zones = cam.get("zones", [])
            row.rules = cam.get("rules")
            s.merge(row)

    def list_cameras(self) -> list[dict]:
        """All cameras as dicts."""
        with self.session() as s:
            rows = s.scalars(select(Camera).order_by(Camera.id)).all()
            return [{"id": r.id, "name": r.name, "source": r.source,
                     "location": r.location, "enabled": r.enabled,
                     "zones": r.zones or [], "rules": r.rules}
                    for r in rows]

    def delete_camera(self, camera_id: str) -> bool:
        """Remove a camera (its violation history is kept)."""
        with self._write_lock, self.session() as s:
            row = s.get(Camera, camera_id)
            if row is None:
                return False
            s.delete(row)
            return True

    # ---------------------------- violations ---------------------------
    def add_violation(self, data: dict, snapshot: str | None = None) -> int:
        """Store a violation (``Violation.to_dict()``); returns its id."""
        created = data.get("timestamp")
        with self._write_lock, self.session() as s:
            row = ViolationRecord(
                camera_id=data["camera_id"], type=data["type"],
                severity=data["severity"], message=data["message"],
                confidence=float(data.get("confidence") or 0.0),
                bbox=data.get("box"), track_id=data.get("track_id"),
                zone=data.get("zone"), snapshot=snapshot,
                created_at=(datetime.fromtimestamp(created, timezone.utc)
                            if created else utcnow()))
            s.add(row)
            s.flush()
            return row.id

    def query_violations(self, camera_id: str | None = None,
                         vtype: str | None = None,
                         severity: str | None = None,
                         since: datetime | None = None,
                         until: datetime | None = None,
                         limit: int = 200, offset: int = 0) -> list[dict]:
        """Filtered violation history, newest first."""
        stmt = select(ViolationRecord)
        if camera_id:
            stmt = stmt.where(ViolationRecord.camera_id == camera_id)
        if vtype:
            stmt = stmt.where(ViolationRecord.type == vtype)
        if severity:
            stmt = stmt.where(ViolationRecord.severity == severity)
        if since:
            stmt = stmt.where(ViolationRecord.created_at >= since)
        if until:
            stmt = stmt.where(ViolationRecord.created_at <= until)
        stmt = stmt.order_by(ViolationRecord.created_at.desc(),
                             ViolationRecord.id.desc())
        stmt = stmt.limit(limit).offset(offset)
        with self.session() as s:
            return [r.to_dict() for r in s.scalars(stmt).all()]

    def get_violation(self, violation_id: int) -> dict | None:
        """One violation by id."""
        with self.session() as s:
            row = s.get(ViolationRecord, violation_id)
            return row.to_dict() if row else None

    def acknowledge(self, violation_id: int) -> bool:
        """Mark a violation as reviewed."""
        with self._write_lock, self.session() as s:
            row = s.get(ViolationRecord, violation_id)
            if row is None:
                return False
            row.acknowledged = True
            return True

    def stats(self, since: datetime | None = None) -> dict:
        """Counts by type, camera, severity and hour (for dashboards)."""
        if since is None:
            since = utcnow() - timedelta(days=7)
        col = ViolationRecord
        with self.session() as s:
            def grouped(field):
                rows = s.execute(select(field, func.count())
                                 .where(col.created_at >= since)
                                 .group_by(field)).all()
                return {str(k): int(v) for k, v in rows}
            total = s.scalar(select(func.count()).select_from(col)
                             .where(col.created_at >= since)) or 0
            open_count = s.scalar(
                select(func.count()).select_from(col)
                .where(col.created_at >= since,
                       col.acknowledged.is_(False))) or 0
            return {"since": _iso(since), "total": int(total),
                    "open": int(open_count),
                    "by_type": grouped(col.type),
                    "by_camera": grouped(col.camera_id),
                    "by_severity": grouped(col.severity)}

    # ------------------------------ alerts -----------------------------
    def add_alert(self, violation_id: int | None, channel: str, status: str,
                  detail: str = "") -> None:
        """Log one alert delivery attempt."""
        with self._write_lock, self.session() as s:
            s.add(AlertRecord(violation_id=violation_id, channel=channel,
                              status=status, detail=detail[:2000]))

    def recent_alerts(self, limit: int = 100) -> list[dict]:
        """Latest alert attempts."""
        with self.session() as s:
            rows = s.scalars(select(AlertRecord)
                             .order_by(AlertRecord.id.desc())
                             .limit(limit)).all()
            return [r.to_dict() for r in rows]

    def clear(self) -> None:
        """Delete every violation and alert (demo reset)."""
        with self._write_lock, self.session() as s:
            s.query(AlertRecord).delete()
            s.query(ViolationRecord).delete()


_DB: Database | None = None
_DB_LOCK = threading.Lock()


def get_database(url: str | None = None) -> Database:
    """Process-wide database from settings."""
    global _DB
    with _DB_LOCK:
        if _DB is None or (url and url != _DB.url):
            if url is None:
                from safetyvision.config import get_settings
                url = get_settings().database_url
            _DB = Database(url)
        return _DB
