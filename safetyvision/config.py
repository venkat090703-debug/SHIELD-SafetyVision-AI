"""Central settings.

Values come from environment variables (optionally loaded from a ``.env``
file) so the same code runs on a laptop, in Docker and on AWS without
edits. Every setting has a safe local default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - only hit without the dependency
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable ("1", "true", "yes", "on")."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back on bad input."""
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    """Read an int environment variable, falling back on bad input."""
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _resolve(path: str) -> Path:
    """Make a relative path relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class Settings:
    """All runtime settings in one object."""

    # --- models -----------------------------------------------------------
    ppe_model_path: Path = field(
        default_factory=lambda: _resolve(
            os.getenv("PPE_MODEL_PATH", "models/ppe_best.pt")))
    # A COCO model adds "cell phone" and a second "person" opinion.
    coco_model_path: str = field(
        default_factory=lambda: str(_resolve(
            os.getenv("COCO_MODEL_PATH", "models/yolov8n.pt"))))
    use_coco_model: bool = field(
        default_factory=lambda: _env_bool("USE_COCO_MODEL", True))
    conf_threshold: float = field(
        default_factory=lambda: _env_float("CONF_THRESHOLD", 0.35))
    iou_threshold: float = field(
        default_factory=lambda: _env_float("IOU_THRESHOLD", 0.5))
    img_size: int = field(default_factory=lambda: _env_int("IMG_SIZE", 512))
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "cpu"))

    # --- storage ----------------------------------------------------------
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(PROJECT_ROOT / 'data' / 'safety.db').as_posix()}"))
    snapshot_dir: Path = field(
        default_factory=lambda: _resolve(
            os.getenv("SNAPSHOT_DIR", "data/snapshots")))
    s3_bucket: str = field(default_factory=lambda: os.getenv("S3_BUCKET", ""))
    s3_prefix: str = field(
        default_factory=lambda: os.getenv("S3_PREFIX", "snapshots/"))
    policy_file: Path = field(
        default_factory=lambda: _resolve(
            os.getenv("POLICY_FILE", "config/policies.yaml")))
    cameras_file: Path = field(
        default_factory=lambda: _resolve(
            os.getenv("CAMERAS_FILE", "config/cameras.yaml")))
    log_dir: Path = field(
        default_factory=lambda: _resolve(os.getenv("LOG_DIR", "logs")))

    # --- alerts -----------------------------------------------------------
    alert_cooldown_s: float = field(
        default_factory=lambda: _env_float("ALERT_COOLDOWN_S", 30.0))
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", ""))
    smtp_port: int = field(default_factory=lambda: _env_int("SMTP_PORT", 587))
    smtp_user: str = field(default_factory=lambda: os.getenv("SMTP_USER", ""))
    smtp_password: str = field(
        default_factory=lambda: os.getenv("SMTP_PASSWORD", ""))
    alert_email_to: str = field(
        default_factory=lambda: os.getenv("ALERT_EMAIL_TO", ""))
    twilio_sid: str = field(
        default_factory=lambda: os.getenv("TWILIO_ACCOUNT_SID", ""))
    twilio_token: str = field(
        default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    twilio_from: str = field(
        default_factory=lambda: os.getenv("TWILIO_FROM", ""))
    alert_sms_to: str = field(
        default_factory=lambda: os.getenv("ALERT_SMS_TO", ""))
    webhook_url: str = field(
        default_factory=lambda: os.getenv("ALERT_WEBHOOK_URL", ""))

    # --- API --------------------------------------------------------------
    api_url: str = field(
        default_factory=lambda: os.getenv("API_URL", "http://127.0.0.1:8000"))
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))

    def ensure_dirs(self) -> None:
        """Create the folders the app writes to."""
        for path in (self.snapshot_dir, self.log_dir,
                     PROJECT_ROOT / "data"):
            path.mkdir(parents=True, exist_ok=True)


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide settings (created on first use)."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
        _SETTINGS.ensure_dirs()
    return _SETTINGS


def reset_settings() -> None:
    """Forget cached settings (used by tests after changing env vars)."""
    global _SETTINGS
    _SETTINGS = None
