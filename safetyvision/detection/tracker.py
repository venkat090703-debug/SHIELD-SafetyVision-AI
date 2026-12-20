"""Light-weight IoU tracker for people.

Tracking gives each person a stable id across frames. The id is used for

* alert de-duplication (one alert per person, not one per frame),
* motion features (speed -> "running"), and posture over time ("fall").

A greedy IoU match is plenty for CCTV frame rates and needs no extra
dependency. Tracks that are not seen for ``max_age`` seconds are dropped.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from safetyvision.detection.types import Detection, iou


@dataclass
class Track:
    """State kept for one tracked person."""

    track_id: int
    box: tuple[float, float, float, float]
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    hits: int = 1

    def speed(self) -> float:
        """Foot-point speed in *body heights per second* (scale-free).

        Using the person's own height as the unit makes the value
        independent of camera distance and resolution.
        """
        if len(self.history) < 3:
            return 0.0
        t0, x0, y0, h0 = self.history[0]
        t1, x1, y1, h1 = self.history[-1]
        dt = t1 - t0
        height = (h0 + h1) / 2
        if dt <= 0 or height <= 0:
            return 0.0
        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return dist / height / dt


class IoUTracker:
    """Greedy IoU tracker."""

    def __init__(self, iou_threshold: float = 0.3, max_age: float = 1.5,
                 history_seconds: float = 1.5, max_jump: float = 1.0):
        self.iou_threshold = iou_threshold
        # Fast movers at low processing FPS barely overlap between frames,
        # so a centre-distance match (in body heights) is the fallback.
        self.max_jump = max_jump
        self.max_age = max_age
        self.history_seconds = history_seconds
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, people: list[Detection], timestamp: float
               ) -> list[Detection]:
        """Assign ``track_id`` to each person detection (in place)."""
        # Score every (track, detection) pair and match best-first.
        pairs = []
        for tid, track in self.tracks.items():
            for idx, det in enumerate(people):
                score = self._match_score(track.box, det)
                if score > 0:
                    pairs.append((score, tid, idx))
        pairs.sort(reverse=True)
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for _, tid, idx in pairs:
            if tid in used_tracks or idx in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(idx)
            self._assign(self.tracks[tid], people[idx], timestamp)
        for idx, det in enumerate(people):
            if idx not in used_dets:
                track = Track(self._next_id, det.box, timestamp)
                self.tracks[self._next_id] = track
                self._next_id += 1
                self._assign(track, det, timestamp, new=True)
        # Forget stale tracks.
        for tid in [t for t, tr in self.tracks.items()
                    if timestamp - tr.last_seen > self.max_age]:
            del self.tracks[tid]
        return people

    def _match_score(self, box, det: Detection) -> float:
        """IoU if it is high enough, else a smaller distance-based score.

        Distance matches always score below ``iou_threshold`` so a real
        overlap match wins whenever one exists.
        """
        overlap = iou(box, det.box)
        if overlap >= self.iou_threshold:
            return overlap
        prev_h = box[3] - box[1]
        if prev_h <= 0 or det.height <= 0:
            return 0.0
        if not 0.7 <= det.height / prev_h <= 1.4:     # very different size
            return 0.0
        pcx, pcy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        cx, cy = det.center
        jump = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5 / prev_h
        if jump >= self.max_jump:
            return 0.0
        return self.iou_threshold * 0.99 * (1 - jump / self.max_jump)

    def _assign(self, track: Track, det: Detection, ts: float,
                new: bool = False) -> None:
        det.track_id = track.track_id
        track.box = det.box
        track.last_seen = ts
        if not new:
            track.hits += 1
        fx, fy = det.foot_point
        track.history.append((ts, fx, fy, det.height))
        keep = self.history_seconds
        while track.history and ts - track.history[0][0] > keep:
            track.history.popleft()

    def get(self, track_id: int | None) -> Track | None:
        """Track by id (``None`` if unknown)."""
        return self.tracks.get(track_id) if track_id is not None else None
