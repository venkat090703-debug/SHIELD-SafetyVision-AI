"""Zones, policy and the rule engine."""

import pytest

from safetyvision.rules import policy as P
from safetyvision.rules.engine import Debouncer, RuleEngine
from safetyvision.rules.zones import (
    CameraConfig,
    Zone,
    load_cameras,
    point_in_polygon,
    save_cameras,
)
from tests.conftest import box, person

SIZE = (1000, 800)
SQUARE = [(0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0)]


def engine(zones=None, rules=None, overrides=None):
    cam = CameraConfig("cam", "Cam", "0", zones=zones or [], rules=rules)
    return RuleEngine(cam, P.load_policy(overrides=overrides))


def types(violations):
    return sorted(v.type for v in violations)


# ----------------------------------------------------------------- zones
def test_point_in_polygon():
    assert point_in_polygon(0.75, 0.75, SQUARE)
    assert not point_in_polygon(0.2, 0.2, SQUARE)


def test_zone_validation():
    with pytest.raises(ValueError):
        Zone("bad", "lava", SQUARE)
    with pytest.raises(ValueError):
        Zone("bad", "restricted", [(0, 0), (1, 1)])
    with pytest.raises(ValueError):
        Zone("bad", "restricted", [(0, 0), (2, 0), (1, 1)])


def test_camera_yaml_roundtrip(tmp_path):
    cam = CameraConfig("c1", "Gate", "data/x.mp4", "Site",
                       zones=[Zone("Pit", "restricted", SQUARE)],
                       rules=[P.NO_HELMET])
    path = tmp_path / "cams.yaml"
    save_cameras(path, [cam])
    loaded = load_cameras(path)
    assert loaded[0].to_dict() == cam.to_dict()
    assert loaded[0].rule_enabled(P.NO_HELMET)
    assert not loaded[0].rule_enabled(P.RUNNING)
    assert load_cameras(tmp_path / "missing.yaml") == []


# ----------------------------------------------------------------- policy
def test_policy_merge_and_validation(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("rules:\n  no_vest:\n    severity: critical\n")
    pol = P.load_policy(path)
    assert pol["rules"]["no_vest"]["severity"] == "critical"
    assert pol["rules"]["no_vest"]["min_conf"] == 0.40     # default kept
    with pytest.raises(ValueError):
        P.load_policy(overrides={"rules": {"no_vest": {"severity": "meh"}}})
    with pytest.raises(ValueError):
        P.load_policy(overrides={"rules": {"flying": {"severity": "low"}}})


# ----------------------------------------------------------------- PPE
def test_explicit_no_helmet_attached_to_person():
    eng = engine()
    dets = [person(100, 100, 200, 400),
            box("no_helmet", 130, 100, 170, 140, 0.8),
            box("helmet", 500, 100, 540, 140)]       # someone else's
    out = eng.evaluate(dets, SIZE, 0.0, debounce=False)
    helmet = [v for v in out if v.type == P.NO_HELMET]
    assert len(helmet) == 1
    assert helmet[0].box == (100, 100, 200, 400)     # reported on person


def test_inferred_no_helmet_only_for_large_people():
    eng = engine(overrides={"rules": {"no_helmet": {"infer_missing": True}}})
    small = person(600, 100, 640, 180)               # 80 px tall
    big = person(100, 100, 200, 400)                 # 300 px tall
    out = eng.evaluate([small, big], SIZE, 0.0, debounce=False)
    flagged = [v.box for v in out if v.type == P.NO_HELMET]
    assert flagged == [big.box]


def test_helmet_on_head_clears_person():
    eng = engine(overrides={"rules": {"no_helmet": {"infer_missing": True}}})
    dets = [person(100, 100, 200, 400), box("helmet", 125, 95, 175, 150),
            box("vest", 110, 180, 190, 300)]
    out = eng.evaluate(dets, SIZE, 0.0, debounce=False)
    assert P.NO_HELMET not in types(out)
    assert P.NO_VEST not in types(out)


def test_low_confidence_negative_is_ignored():
    eng = engine(overrides={"rules": {"no_helmet": {"infer_missing": False}}})
    dets = [box("no_helmet", 10, 10, 40, 40, conf=0.2)]
    assert eng.evaluate(dets, SIZE, 0.0, debounce=False) == []


def test_explicit_no_vest_without_person():
    eng = engine()
    out = eng.evaluate([box("no_vest", 10, 10, 80, 120)], SIZE, 0.0,
                       debounce=False)
    assert types(out) == [P.NO_VEST]


# ----------------------------------------------------------------- phones
def test_phone_held_by_person():
    eng = engine(overrides={"rules": {"no_helmet": {"enabled": False}}})
    dets = [person(100, 100, 200, 400), box("phone", 150, 200, 170, 230)]
    assert types(eng.evaluate(dets, SIZE, 0.0, debounce=False)) == \
        [P.PHONE_USAGE]


def test_loose_phone_needs_person():
    eng = engine()
    dets = [box("phone", 150, 200, 170, 230)]
    assert eng.evaluate(dets, SIZE, 0.0, debounce=False) == []


def test_phone_in_phone_free_zone():
    zone = Zone("Machine floor", "phone_free", SQUARE)
    eng = engine([zone], overrides={"rules": {"no_helmet":
                                              {"enabled": False}}})
    dets = [person(600, 450, 700, 750), box("phone", 640, 550, 660, 580)]
    out = eng.evaluate(dets, SIZE, 0.0, debounce=False)
    assert types(out) == [P.PHONE_IN_ZONE]
    assert out[0].zone == "Machine floor"


# ----------------------------------------------------------------- zones
def test_restricted_entry_uses_feet():
    zone = Zone("Pit", "restricted", SQUARE)
    eng = engine([zone], rules=[P.RESTRICTED_ENTRY])
    inside = person(600, 300, 700, 600)    # feet at y=600 (0.75)
    outside = person(100, 100, 200, 300)
    out = eng.evaluate([inside, outside], SIZE, 0.0, debounce=False)
    assert [v.box for v in out] == [inside.box]
    assert out[0].severity == "critical"


def test_camera_rule_subset_is_respected():
    eng = engine(rules=[P.CROWDING])
    dets = [person(100, 100, 200, 400), box("no_helmet", 130, 100, 170, 140)]
    assert eng.evaluate(dets, SIZE, 0.0, debounce=False) == []


# ----------------------------------------------------------------- behaviour
def test_running_detected_from_track_speed():
    eng = engine(rules=[P.RUNNING])
    found = []
    for step in range(8):     # 150 px per 0.1 s, body 300 px -> 5 h/s
        x = 50 + step * 150
        found += eng.evaluate([person(x, 100, x + 100, 400)], (2000, 800),
                              step * 0.1, debounce=False)
    assert P.RUNNING in types(found)


def test_walking_is_not_running():
    eng = engine(rules=[P.RUNNING])
    found = []
    for step in range(8):     # 10 px per 0.1 s -> 0.33 h/s
        x = 50 + step * 10
        found += eng.evaluate([person(x, 100, x + 100, 400)], SIZE,
                              step * 0.1, debounce=False)
    assert found == []


def test_person_down():
    eng = engine(rules=[P.FALL])
    out = eng.evaluate([person(100, 500, 400, 600)], SIZE, 0.0,
                       debounce=False)
    assert types(out) == [P.FALL]


def test_crowding():
    eng = engine(rules=[P.CROWDING],
                 overrides={"rules": {"crowding": {"max_people": 3}}})
    people = [person(i * 60, 100, i * 60 + 50, 200) for i in range(5)]
    out = eng.evaluate(people, SIZE, 0.0, debounce=False)
    assert types(out) == [P.CROWDING]


# ----------------------------------------------------------------- debounce
def test_debouncer_needs_repeats_in_window():
    deb = Debouncer(needed=2, window=1.0)
    assert not deb.hit("k", 0.0)
    assert deb.hit("k", 0.5)
    assert not deb.hit("j", 0.0)
    assert not deb.hit("j", 2.0)       # first hit fell out of the window
    deb.prune(10.0)
    assert deb._hits == {}


def test_engine_debounce_confirms_on_second_frame():
    zone = Zone("Pit", "restricted", SQUARE)
    eng = engine([zone], rules=[P.RESTRICTED_ENTRY])
    assert eng.evaluate([person(600, 300, 700, 600)], SIZE, 0.0) == []
    out = eng.evaluate([person(602, 300, 702, 600)], SIZE, 0.3)
    assert types(out) == [P.RESTRICTED_ENTRY]


def test_fall_needs_four_sightings():
    eng = engine(rules=[P.FALL])
    results = [eng.evaluate([person(100 + i, 500, 400 + i, 600)], SIZE,
                            i * 0.3) for i in range(4)]
    assert [len(r) for r in results] == [0, 0, 0, 1]


@pytest.mark.parametrize("box_, conf", [
    ((0, 500, 300, 600), 0.9),        # cut by the left frame edge
    ((100, 300, 990, 700), 0.9),      # close-up filling the frame
    ((100, 500, 400, 600), 0.4),      # unsure person
])
def test_fall_ignores_cut_closeup_and_unsure_boxes(box_, conf):
    eng = engine(rules=[P.FALL])
    out = eng.evaluate([person(*box_, conf=conf)], SIZE, 0.0,
                       debounce=False)
    assert out == []


def test_partial_person_box_is_not_judged():
    eng = engine(overrides={"rules": {"no_helmet": {"infer_missing": True}}})
    whole = person(100, 100, 200, 400)
    legs = person(105, 250, 195, 400, conf=0.9)      # fragment of `whole`
    dets = [whole, legs, box("helmet", 125, 90, 175, 140)]
    assert eng.evaluate(dets, SIZE, 0.0, debounce=False) == []


def test_unsure_person_is_not_judged():
    eng = engine(overrides={"rules": {"no_helmet": {"infer_missing": True}}})
    out = eng.evaluate([person(100, 100, 200, 400, conf=0.5)], SIZE, 0.0,
                       debounce=False)
    assert out == []


def test_inference_is_off_by_default():
    eng = engine()
    out = eng.evaluate([person(100, 100, 200, 400)], SIZE, 0.0,
                       debounce=False)
    assert out == []


def test_conflicting_vest_boxes_give_benefit_of_doubt():
    eng = engine()
    worker = person(100, 100, 200, 400)
    dets = [worker, box("no_vest", 110, 180, 190, 300, conf=0.45),
            box("vest", 112, 185, 188, 295, conf=0.36)]
    assert eng.evaluate(dets, SIZE, 0.0, debounce=False) == []
    clear = [worker, box("no_vest", 110, 180, 190, 300, conf=0.80),
             box("vest", 112, 185, 188, 295, conf=0.36)]
    assert types(eng.evaluate(clear, SIZE, 0.0, debounce=False)) == \
        [P.NO_VEST]
