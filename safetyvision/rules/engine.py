"""Rule engine: turns detections into safety violations.

Implemented rules (names match ``policy.py``):

=========================  ============================================
no_helmet                  explicit "no helmet" box, or a person with no
                           helmet in the head region (``infer_missing``)
no_vest                    same idea for the torso / safety vest
phone_usage                a phone held by (inside the box of) a person
phone_in_restricted_zone   a phone inside a ``phone_free``/``restricted``
                           zone
restricted_area_entry      a person's feet inside a ``restricted`` zone
running                    tracked foot speed above N body-heights/second
person_down                person box much wider than tall (fall)
crowding                   more than N people in view
=========================  ============================================

Every candidate goes through a *debouncer*: it must repeat on
``persist_frames`` frames within ``persist_window_s`` seconds before it is
reported. Single images (API / upload) skip the debouncer.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from safetyvision.detection import labels as L
from safetyvision.detection.tracker import IoUTracker
from safetyvision.detection.types import Box, Detection, overlap_ratio
from safetyvision.rules import policy as P
from safetyvision.rules.zones import CameraConfig


@dataclass
class Violation:
    """A confirmed (or candidate) safety violation."""

    type: str
    severity: str
    message: str
    camera_id: str
    confidence: float = 0.0
    box: Box | None = None
    track_id: int | None = None
    zone: str | None = None
    timestamp: float = field(default_factory=time.time)
    key: str = ""        # identity used for debounce / alert cooldown

    @property
    def title(self) -> str:
        """Human readable type."""
        return P.TITLES.get(self.type, self.type)

    def to_dict(self) -> dict:
        """JSON-friendly dict."""
        return {"type": self.type, "title": self.title,
                "severity": self.severity, "message": self.message,
                "camera_id": self.camera_id,
                "confidence": round(self.confidence, 3),
                "box": [round(v, 1) for v in self.box] if self.box else None,
                "track_id": self.track_id, "zone": self.zone,
                "timestamp": self.timestamp}


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def head_region(person: Box, share: float = 0.35) -> Box:
    """Top part of a person box, where a helmet should be.

    Reaches 10% above the box because helmets often stick out of it.
    """
    x1, y1, x2, y2 = person
    h = y2 - y1
    return x1, y1 - h * 0.10, x2, y1 + h * share


def is_fragment(person: Detection, people: list[Detection],
                share: float = 0.8) -> bool:
    """True if ``person`` lies mostly inside a larger person box.

    Detectors sometimes add a second box for part of a body (legs, upper
    half). Such fragments have no head in view and must not be judged
    for missing PPE.
    """
    area = person.width * person.height
    return any(other is not person
               and other.width * other.height > area
               and overlap_ratio(person.box, other.box) >= share
               for other in people)


def torso_region(person: Box) -> Box:
    """Middle part of a person box, where a vest should be."""
    x1, y1, x2, y2 = person
    h = y2 - y1
    return x1, y1 + h * 0.2, x2, y1 + h * 0.75


def expand(box: Box, ratio: float, width: int, height: int) -> Box:
    """Grow a box by ``ratio`` on every side, clipped to the frame."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * ratio, (y2 - y1) * ratio
    return (max(0, x1 - dx), max(0, y1 - dy),
            min(width, x2 + dx), min(height, y2 + dy))


def owner_of(item: Detection, people: list[Detection],
             min_overlap: float = 0.5, region=None) -> Detection | None:
    """The person whose box (or ``region(box)``) best contains ``item``."""
    best, best_score = None, min_overlap
    for person in people:
        target = region(person.box) if region else person.box
        score = overlap_ratio(item.box, target)
        if score >= best_score:
            best, best_score = person, score
    return best


def grid_key(box: Box, width: int, height: int, cells: int = 8) -> str:
    """Coarse location key for boxes without a track id."""
    cx = (box[0] + box[2]) / 2 / max(width, 1)
    cy = (box[1] + box[3]) / 2 / max(height, 1)
    return f"g{int(cx * cells)}-{int(cy * cells)}"


class Debouncer:
    """Confirms keys that repeat ``needed`` times within ``window`` s."""

    def __init__(self, needed: int = 2, window: float = 3.0):
        self.needed = max(1, needed)
        self.window = window
        self._hits: dict[str, deque] = defaultdict(deque)

    def hit(self, key: str, ts: float, needed: int | None = None) -> bool:
        """Record a sighting; True once the key is confirmed.

        ``needed`` overrides the default count for stricter rules.
        """
        hits = self._hits[key]
        hits.append(ts)
        while hits and ts - hits[0] > self.window:
            hits.popleft()
        return len(hits) >= (needed or self.needed)

    def prune(self, ts: float) -> None:
        """Drop keys not seen within the window (keeps memory flat)."""
        for key in [k for k, v in self._hits.items()
                    if not v or ts - v[-1] > self.window]:
            del self._hits[key]


class RuleEngine:
    """Evaluates the safety policy for one camera."""

    def __init__(self, camera: CameraConfig, policy: dict | None = None,
                 use_tracking: bool = True):
        self.camera = camera
        self.policy = policy or P.load_policy()
        general = self.policy["general"]
        self.min_person_h = general["min_person_height_px"]
        self.debouncer = Debouncer(general["persist_frames"],
                                   general["persist_window_s"])
        self.tracker = IoUTracker() if use_tracking else None

    # ------------------------------------------------------------------
    def _rule(self, name: str) -> dict | None:
        rule = self.policy["rules"].get(name)
        if not rule or not rule.get("enabled", True):
            return None
        if not self.camera.rule_enabled(name):
            return None
        return rule

    def _make(self, vtype: str, rule: dict, message: str, key: str,
              det: Detection | None = None, conf: float | None = None,
              zone: str | None = None, ts: float | None = None) -> Violation:
        return Violation(
            type=vtype, severity=rule["severity"], message=message,
            camera_id=self.camera.id,
            confidence=conf if conf is not None else (
                det.confidence if det else 0.0),
            box=det.box if det else None,
            track_id=det.track_id if det else None, zone=zone,
            timestamp=ts or time.time(), key=f"{vtype}:{key}")

    @staticmethod
    def _who(person: Detection | None, fallback: str) -> str:
        if person is not None and person.track_id is not None:
            return f"t{person.track_id}"
        return fallback

    # ------------------------------------------------------------------
    def evaluate(self, detections: list[Detection],
                 frame_size: tuple[int, int],
                 timestamp: float | None = None,
                 debounce: bool = True) -> list[Violation]:
        """Run every enabled rule.

        Args:
            detections: canonical detections for one frame.
            frame_size: ``(width, height)`` of that frame.
            timestamp: frame time (defaults to now).
            debounce: False for single images - report immediately.

        Returns:
            Confirmed violations for this frame.
        """
        ts = timestamp if timestamp is not None else time.time()
        width, height = frame_size
        people = [d for d in detections if d.label == L.PERSON]
        if self.tracker is not None:
            self.tracker.update(people, ts)

        candidates: list[Violation] = []
        candidates += self._ppe_rules(detections, people, width, height, ts)
        candidates += self._phone_rules(detections, people, width, height, ts)
        candidates += self._zone_rules(people, width, height, ts)
        candidates += self._behaviour_rules(people, width, height, ts)

        if not debounce:
            return candidates
        confirmed = [v for v in candidates if self.debouncer.hit(
            v.key, ts, self.policy["rules"][v.type].get("persist_frames"))]
        self.debouncer.prune(ts)
        return confirmed

    # ------------------------------------------------------------------
    def _ppe_rules(self, dets, people, width, height, ts):
        out: list[Violation] = []
        checks = (
            (P.NO_HELMET, L.NO_HELMET, L.HELMET, head_region, "helmet"),
            (P.NO_VEST, L.NO_VEST, L.VEST, torso_region, "safety vest"),
        )
        for vtype, neg_label, pos_label, region, word in checks:
            rule = self._rule(vtype)
            if rule is None:
                continue
            flagged: set[int] = set()     # people already reported
            positives = [d for d in dets if d.label == pos_label]
            margin = rule.get("conflict_margin", 0.15)
            # 1) explicit negative detections from the PPE model
            for det in dets:
                if det.label != neg_label or det.confidence < rule["min_conf"]:
                    continue
                person = owner_of(det, people, 0.5)
                # Conflict: the model also sees the PPE item on the same
                # body part with similar confidence -> benefit of doubt.
                if any(p.confidence >= det.confidence - margin
                       and overlap_ratio(p.box, det.box) >= 0.3
                       for p in positives):
                    if person is not None:
                        flagged.add(id(person))
                    continue
                if person is not None:
                    if id(person) in flagged:
                        continue
                    flagged.add(id(person))
                key = self._who(person, grid_key(det.box, width, height))
                target = person or det
                out.append(self._make(
                    vtype, rule, f"Worker without {word} detected.", key,
                    target, conf=det.confidence, ts=ts))
            # 2) inferred: a large, clearly visible person with no
            #    positive PPE box in the right body region
            if not rule.get("infer_missing"):
                continue
            for person in people:
                if id(person) in flagged:
                    continue
                if person.height < max(rule["infer_min_height_px"],
                                       self.min_person_h):
                    continue
                # Inferring "missing" PPE needs a confident, whole person.
                if person.confidence < rule.get("infer_min_conf", 0.55):
                    continue
                if is_fragment(person, people):
                    continue
                zone = region(person.box)
                if any(overlap_ratio(p.box, zone) >= 0.3 for p in positives):
                    continue
                # A positive box anywhere on the person also counts
                # (helmet held / vest partly hidden) - be conservative.
                if any(overlap_ratio(p.box, person.box) >= 0.6
                       for p in positives):
                    continue
                out.append(self._make(
                    vtype, rule, f"No {word} found on worker.",
                    self._who(person, grid_key(person.box, width, height)),
                    person, ts=ts))
        return out

    def _phone_rules(self, dets, people, width, height, ts):
        out: list[Violation] = []
        usage = self._rule(P.PHONE_USAGE)
        in_zone = self._rule(P.PHONE_IN_ZONE)
        if usage is None and in_zone is None:
            return out
        zones = [z for z in self.camera.zones
                 if z.kind in ("phone_free", "restricted")]
        for phone in (d for d in dets if d.label == L.PHONE):
            holder = owner_of(phone, people, 0.3,
                              region=lambda b: expand(b, 0.1, width, height))
            cx, cy = phone.center
            zone = next((z for z in zones
                         if z.contains(cx, cy, width, height)), None)
            if zone is not None and in_zone is not None \
                    and phone.confidence >= in_zone["min_conf"]:
                out.append(self._make(
                    P.PHONE_IN_ZONE, in_zone,
                    f"Mobile phone used inside '{zone.name}'.",
                    f"{zone.name}:{self._who(holder, 'z')}",
                    holder or phone, conf=phone.confidence, zone=zone.name,
                    ts=ts))
                continue
            if usage is None or phone.confidence < usage["min_conf"]:
                continue
            if usage.get("require_person", True) and holder is None:
                continue
            out.append(self._make(
                P.PHONE_USAGE, usage, "Worker using a mobile phone.",
                self._who(holder, grid_key(phone.box, width, height)),
                holder or phone, conf=phone.confidence, ts=ts))
        return out

    def _zone_rules(self, people, width, height, ts):
        rule = self._rule(P.RESTRICTED_ENTRY)
        if rule is None:
            return []
        out = []
        for zone in (z for z in self.camera.zones if z.kind == "restricted"):
            for person in people:
                if person.confidence < rule.get("min_conf", 0.0):
                    continue
                fx, fy = person.foot_point
                if zone.contains(fx, fy, width, height):
                    out.append(self._make(
                        P.RESTRICTED_ENTRY, rule,
                        f"Person entered restricted zone '{zone.name}'.",
                        f"{zone.name}:{self._who(person, 'p')}", person,
                        zone=zone.name, ts=ts))
        return out

    def _looks_down(self, person: Detection, rule: dict, width: int,
                    height: int) -> bool:
        """A whole, confident, not-close-up person box much wider than tall.

        Boxes cut by the frame edge (feet only, half bodies) and close-ups
        are wide for reasons that have nothing to do with a fall.
        """
        if person.height <= 0 or person.confidence < rule.get("min_conf",
                                                              0.0):
            return False
        if person.width / person.height < rule["aspect_ratio"]:
            return False
        if person.width < self.min_person_h:
            return False
        margin_x, margin_y = width * 0.02, height * 0.02
        x1, y1, x2, y2 = person.box
        if x1 <= margin_x or y1 <= margin_y or x2 >= width - margin_x \
                or y2 >= height - margin_y:
            return False
        area_share = person.width * person.height / max(width * height, 1)
        return area_share <= rule.get("max_area_share", 1.0)

    def _behaviour_rules(self, people, width, height, ts):
        out: list[Violation] = []
        running = self._rule(P.RUNNING)
        fall = self._rule(P.FALL)
        crowd = self._rule(P.CROWDING)
        for person in people:
            if person.height < self.min_person_h * 0.5 and \
                    person.width < self.min_person_h * 0.5:
                continue
            if running and self.tracker is not None and \
                    person.confidence >= running.get("min_conf", 0.0):
                track = self.tracker.get(person.track_id)
                if track is not None and \
                        track.speed() >= running["speed_threshold"]:
                    out.append(self._make(
                        P.RUNNING, running, "Person running in work area.",
                        self._who(person, "p"), person, ts=ts))
            if fall and self._looks_down(person, fall, width, height):
                out.append(self._make(
                    P.FALL, fall,
                    "Person lying on the ground (possible fall).",
                    self._who(person, "p"), person, ts=ts))
        if crowd and len(people) > crowd["max_people"]:
            out.append(self._make(
                P.CROWDING, crowd,
                f"{len(people)} people in view (limit {crowd['max_people']}).",
                "frame", None, conf=1.0, ts=ts))
        return out
