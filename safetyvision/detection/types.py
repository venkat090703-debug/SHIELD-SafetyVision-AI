"""Plain data types shared across the package."""

from __future__ import annotations

from dataclasses import asdict, dataclass

Box = tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels


@dataclass
class Detection:
    """One detected object, already mapped to a canonical label."""

    label: str
    confidence: float
    box: Box
    source: str = "ppe"          # which model produced it
    track_id: int | None = None

    @property
    def width(self) -> float:
        """Box width in pixels."""
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        """Box height in pixels."""
        return max(0.0, self.box[3] - self.box[1])

    @property
    def center(self) -> tuple[float, float]:
        """Box centre point."""
        return ((self.box[0] + self.box[2]) / 2,
                (self.box[1] + self.box[3]) / 2)

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-centre: where a person stands (used for zone checks)."""
        return (self.box[0] + self.box[2]) / 2, self.box[3]

    def to_dict(self) -> dict:
        """JSON-friendly dict."""
        data = asdict(self)
        data["box"] = [round(v, 1) for v in self.box]
        data["confidence"] = round(self.confidence, 3)
        return data


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def overlap_ratio(inner: Box, outer: Box) -> float:
    """Share of ``inner``'s area that lies inside ``outer`` (0-1)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return inter / area if area > 0 else 0.0
