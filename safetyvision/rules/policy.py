"""Safety policy: which rules run, their severity and thresholds.

Policies live in ``config/policies.yaml`` so safety officers can tune them
without touching code. ``DEFAULT_POLICY`` is used for anything missing.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

# Violation types (stored in the database as these strings).
NO_HELMET = "no_helmet"
NO_VEST = "no_vest"
PHONE_USAGE = "phone_usage"
PHONE_IN_ZONE = "phone_in_restricted_zone"
RESTRICTED_ENTRY = "restricted_area_entry"
RUNNING = "running"
FALL = "person_down"
CROWDING = "crowding"

VIOLATION_TYPES = (NO_HELMET, NO_VEST, PHONE_USAGE, PHONE_IN_ZONE,
                   RESTRICTED_ENTRY, RUNNING, FALL, CROWDING)

TITLES = {
    NO_HELMET: "No helmet",
    NO_VEST: "No safety vest",
    PHONE_USAGE: "Mobile phone use",
    PHONE_IN_ZONE: "Phone in restricted zone",
    RESTRICTED_ENTRY: "Restricted area entry",
    RUNNING: "Running (unsafe movement)",
    FALL: "Person down / fall",
    CROWDING: "Crowding",
}

SEVERITIES = ("low", "medium", "high", "critical")

DEFAULT_POLICY: dict = {
    "general": {
        # Ignore people smaller than this (too far away to judge PPE).
        "min_person_height_px": 60,
        # Debounce: a violation must be seen this many times within the
        # window before it is confirmed (kills one-frame false positives).
        "persist_frames": 2,
        "persist_window_s": 3.0,
    },
    "rules": {
        NO_HELMET: {"enabled": True, "severity": "high", "min_conf": 0.40,
                    # Opt-in: also flag people with *no helmet box* in
                    # their head region. Off by default: every missed
                    # helmet (or a motorbike helmet) would become an
                    # alarm; explicit bare-head boxes are more precise.
                    "infer_missing": False, "infer_min_height_px": 110,
                    "infer_min_conf": 0.55},
        NO_VEST: {"enabled": True, "severity": "medium", "min_conf": 0.40,
                  "infer_missing": False, "infer_min_height_px": 140,
                  "infer_min_conf": 0.55},
        PHONE_USAGE: {"enabled": True, "severity": "medium",
                      "min_conf": 0.30, "require_person": True},
        PHONE_IN_ZONE: {"enabled": True, "severity": "high",
                        "min_conf": 0.30},
        RESTRICTED_ENTRY: {"enabled": True, "severity": "critical",
                           "min_conf": 0.5},
        RUNNING: {"enabled": True, "severity": "medium", "min_conf": 0.5,
                  # body heights per second
                  "speed_threshold": 1.5},
        FALL: {"enabled": True, "severity": "critical",
               "aspect_ratio": 1.4, "min_conf": 0.6,
               # whole body in view, not a close-up, seen 4 times
               "max_area_share": 0.35, "persist_frames": 4},
        CROWDING: {"enabled": True, "severity": "medium", "max_people": 12},
    },
}


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def validate_policy(policy: dict) -> dict:
    """Check types/severities; raise ``ValueError`` on a bad policy."""
    for name, rule in policy.get("rules", {}).items():
        if name not in VIOLATION_TYPES:
            raise ValueError(f"Unknown rule '{name}' in policy.")
        if rule.get("severity") not in SEVERITIES:
            raise ValueError(f"Rule '{name}' has bad severity "
                             f"'{rule.get('severity')}'.")
    return policy


def load_policy(path: Path | None = None, overrides: dict | None = None
                ) -> dict:
    """Default policy + YAML file (if it exists) + in-code overrides."""
    policy = copy.deepcopy(DEFAULT_POLICY)
    if path is not None and Path(path).exists():
        with open(path, encoding="utf-8") as fh:
            policy = _deep_merge(policy, yaml.safe_load(fh) or {})
    if overrides:
        policy = _deep_merge(policy, overrides)
    return validate_policy(policy)
