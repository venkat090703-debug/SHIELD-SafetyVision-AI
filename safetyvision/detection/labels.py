"""Canonical labels.

Different datasets name the same thing differently ("Hardhat", "helmet",
"NO-Hardhat", "head", "cell phone" ...). Every model output is mapped to
one small canonical vocabulary so the rule engine never has to care which
model or dataset produced a box.
"""

from __future__ import annotations

import re

PERSON = "person"
HELMET = "helmet"
NO_HELMET = "no_helmet"
VEST = "vest"
NO_VEST = "no_vest"
MASK = "mask"
NO_MASK = "no_mask"
PHONE = "phone"
CONE = "cone"
MACHINERY = "machinery"
VEHICLE = "vehicle"

CANONICAL = (PERSON, HELMET, NO_HELMET, VEST, NO_VEST, MASK, NO_MASK,
             PHONE, CONE, MACHINERY, VEHICLE)

# Keys are lower-case names with everything except letters removed.
_ALIASES = {
    "person": PERSON, "worker": PERSON, "people": PERSON, "human": PERSON,
    "helmet": HELMET, "hardhat": HELMET, "hat": HELMET, "safetyhelmet": HELMET,
    "withhelmet": HELMET,
    "nohelmet": NO_HELMET, "nohardhat": NO_HELMET, "head": NO_HELMET,
    "withouthelmet": NO_HELMET, "nohat": NO_HELMET,
    "vest": VEST, "safetyvest": VEST, "jacket": VEST, "safetyjacket": VEST,
    "reflectivejacket": VEST, "withvest": VEST,
    "novest": NO_VEST, "nosafetyvest": NO_VEST, "nojacket": NO_VEST,
    "withoutvest": NO_VEST,
    "mask": MASK, "facemask": MASK,
    "nomask": NO_MASK, "withoutmask": NO_MASK,
    "cellphone": PHONE, "phone": PHONE, "mobilephone": PHONE,
    "mobile": PHONE, "smartphone": PHONE,
    "safetycone": CONE, "cone": CONE, "trafficcone": CONE,
    "machinery": MACHINERY, "excavator": MACHINERY, "forklift": MACHINERY,
    "vehicle": VEHICLE, "car": VEHICLE, "truck": VEHICLE, "bus": VEHICLE,
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def canonical_label(name: str) -> str | None:
    """Map a raw model/dataset class name to a canonical label.

    Returns ``None`` for classes the system does not use (e.g. COCO "dog").
    """
    return _ALIASES.get(_key(name))


# Colours (BGR) used when drawing boxes.
COLORS = {
    PERSON: (255, 191, 0),
    HELMET: (80, 200, 60), VEST: (80, 200, 60), MASK: (80, 200, 60),
    NO_HELMET: (40, 40, 230), NO_VEST: (40, 40, 230), NO_MASK: (40, 120, 230),
    PHONE: (0, 165, 255),
    CONE: (0, 215, 255), MACHINERY: (160, 160, 160), VEHICLE: (160, 160, 160),
}
