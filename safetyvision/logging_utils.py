"""Logging set-up shared by the API, the dashboard and the scripts."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False
FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(log_dir: Path | None = None,
                  level: int = logging.INFO) -> None:
    """Configure console logging and, if ``log_dir`` is given, a file log.

    Safe to call more than once; only the first call has an effect.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(
            log_dir / "app.log", maxBytes=2_000_000, backupCount=3,
            encoding="utf-8"))
    logging.basicConfig(level=level, format=FORMAT, handlers=handlers)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)
