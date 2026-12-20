"""Camera and zone configuration.

Zones are polygons in *normalised* coordinates (0-1 of frame width and
height), so the same config works at any stream resolution.

``kind`` is one of:

* ``restricted``  - no person may enter (machinery, high voltage ...)
* ``phone_free``  - phones are not allowed here (operational area)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ZONE_KINDS = ("restricted", "phone_free")


@dataclass
class Zone:
    """A named polygon on a camera view."""

    name: str
    kind: str
    polygon: list[tuple[float, float]]

    def __post_init__(self):
        if self.kind not in ZONE_KINDS:
            raise ValueError(f"Unknown zone kind '{self.kind}' "
                             f"(use one of {ZONE_KINDS}).")
        if len(self.polygon) < 3:
            raise ValueError(f"Zone '{self.name}' needs at least 3 points.")
        self.polygon = [(float(x), float(y)) for x, y in self.polygon]
        for x, y in self.polygon:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"Zone '{self.name}' points must be normalised 0-1.")

    def pixel_polygon(self, width: int, height: int) -> list[tuple[int, int]]:
        """Polygon scaled to a frame size."""
        return [(int(x * width), int(y * height)) for x, y in self.polygon]

    def contains(self, x: float, y: float, width: int, height: int) -> bool:
        """Is pixel point (x, y) inside the zone? (ray casting)."""
        return point_in_polygon(x / width, y / height, self.polygon)

    def to_dict(self) -> dict:
        """Serialisable form."""
        return {"name": self.name, "kind": self.kind,
                "polygon": [list(p) for p in self.polygon]}


def point_in_polygon(x: float, y: float,
                     polygon: list[tuple[float, float]]) -> bool:
    """Even-odd ray casting test."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


@dataclass
class CameraConfig:
    """One camera: where its video comes from and which rules apply."""

    id: str
    name: str
    source: str
    location: str = ""
    enabled: bool = True
    zones: list[Zone] = field(default_factory=list)
    rules: list[str] | None = None   # None = every enabled policy rule

    @classmethod
    def from_dict(cls, data: dict) -> "CameraConfig":
        """Build from a YAML / JSON dict."""
        if not data.get("id"):
            raise ValueError("Camera needs an 'id'.")
        zones = [Zone(z["name"], z.get("kind", "restricted"), z["polygon"])
                 for z in data.get("zones") or []]
        return cls(id=str(data["id"]), name=data.get("name", data["id"]),
                   source=str(data.get("source", "0")),
                   location=data.get("location", ""),
                   enabled=bool(data.get("enabled", True)),
                   zones=zones, rules=data.get("rules"))

    def to_dict(self) -> dict:
        """Serialisable form."""
        return {"id": self.id, "name": self.name, "source": self.source,
                "location": self.location, "enabled": self.enabled,
                "zones": [z.to_dict() for z in self.zones],
                "rules": self.rules}

    def rule_enabled(self, rule: str) -> bool:
        """Does this camera run ``rule``?"""
        return self.rules is None or rule in self.rules


def load_cameras(path: Path) -> list[CameraConfig]:
    """Read ``cameras.yaml``. A missing file gives an empty list."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return [CameraConfig.from_dict(c) for c in data.get("cameras", [])]


def save_cameras(path: Path, cameras: list[CameraConfig]) -> None:
    """Write ``cameras.yaml``."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump({"cameras": [c.to_dict() for c in cameras]}, fh,
                       sort_keys=False)
