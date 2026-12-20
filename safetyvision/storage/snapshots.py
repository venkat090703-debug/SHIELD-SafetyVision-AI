"""Violation snapshot storage.

Snapshots (annotated JPEGs of the moment a violation fired) are written to
a local folder; if ``S3_BUCKET`` is set they are also uploaded to Amazon S3
and the ``s3://`` URI is what gets stored in the database.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from safetyvision.logging_utils import get_logger

log = get_logger(__name__)


class SnapshotStore:
    """Save JPEG snapshots locally and optionally to S3."""

    def __init__(self, local_dir: Path, s3_bucket: str = "",
                 s3_prefix: str = "snapshots/", jpeg_quality: int = 85):
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self.jpeg_quality = jpeg_quality
        self._s3 = None
        if s3_bucket:
            try:
                import boto3
                self._s3 = boto3.client("s3")
            except Exception as exc:   # missing boto3 / credentials
                log.warning("S3 disabled (%s); saving snapshots locally.", exc)

    def save(self, frame: np.ndarray, camera_id: str, vtype: str) -> str:
        """Write a snapshot; return its local path or ``s3://`` URI."""
        stamp = time.strftime("%Y%m%d")
        name = f"{camera_id}_{vtype}_{int(time.time() * 1000)}.jpg"
        folder = self.local_dir / stamp
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise ValueError("Could not encode snapshot as JPEG.")
        path.write_bytes(buf.tobytes())
        if self._s3 is not None:
            key = f"{self.s3_prefix}{stamp}/{name}"
            try:
                self._s3.put_object(Bucket=self.s3_bucket, Key=key,
                                    Body=buf.tobytes(),
                                    ContentType="image/jpeg")
                return f"s3://{self.s3_bucket}/{key}"
            except Exception as exc:
                log.error("S3 upload failed, kept local copy: %s", exc)
        return str(path.relative_to(self.local_dir.parent)
                   if self.local_dir.parent in path.parents else path)

    def resolve(self, ref: str) -> Path | None:
        """Local file for a stored snapshot reference (None if remote)."""
        if not ref or ref.startswith("s3://"):
            return None
        path = Path(ref)
        if not path.is_absolute():
            path = self.local_dir.parent / path
        # Never serve files outside the snapshot folder.
        try:
            path.resolve().relative_to(self.local_dir.resolve())
        except ValueError:
            return None
        return path if path.exists() else None
