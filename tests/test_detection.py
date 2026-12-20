"""Labels, geometry, tracker and detector helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from safetyvision.detection import labels as L
from safetyvision.detection.detector import (
    ModelLoadError,
    load_yolo,
    merge_people,
    results_to_detections,
)
from safetyvision.detection.tracker import IoUTracker
from safetyvision.detection.types import Detection, iou, overlap_ratio
from tests.conftest import box, person


@pytest.mark.parametrize("raw, expected", [
    ("Hardhat", L.HELMET), ("NO-Hardhat", L.NO_HELMET), ("head", L.NO_HELMET),
    ("Safety Vest", L.VEST), ("NO-Safety Vest", L.NO_VEST),
    ("cell phone", L.PHONE), ("Person", L.PERSON), ("Safety Cone", L.CONE),
    ("dog", None), ("helmet", L.HELMET),
])
def test_canonical_label(raw, expected):
    assert L.canonical_label(raw) == expected


def test_iou_and_overlap():
    a = (0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, (20, 20, 30, 30)) == 0.0
    assert iou(a, (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert overlap_ratio((2, 2, 4, 4), a) == pytest.approx(1.0)
    assert overlap_ratio((8, 8, 12, 12), a) == pytest.approx(0.25)


def test_detection_properties():
    det = Detection("person", 0.9, (10, 20, 30, 80))
    assert det.width == 20 and det.height == 60
    assert det.center == (20, 50)
    assert det.foot_point == (20, 80)
    assert det.to_dict()["box"] == [10, 20, 30, 80]


def test_merge_people_removes_duplicates():
    ppe = [person(0, 0, 100, 200)]
    coco = [person(2, 2, 101, 198), person(300, 0, 400, 200),
            box("phone", 50, 50, 60, 70)]
    merged = merge_people(ppe, coco)
    assert sum(d.label == "person" for d in merged) == 2
    assert any(d.label == "phone" for d in merged)


class _FakeTensor:
    """Mimics ``tensor.cpu().numpy()``."""

    def __init__(self, values):
        self.values = np.array(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _FakeBoxes:
    """Mimics Ultralytics ``Boxes``."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf = _FakeTensor(xyxy), _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self):
        return len(self.conf.values)


def test_results_to_detections_maps_and_filters():
    boxes = _FakeBoxes([[0, 0, 10, 10], [5, 5, 20, 20], [1, 1, 2, 2]],
                       [0.9, 0.8, 0.7], [0, 1, 2])
    result = SimpleNamespace(names={0: "person", 1: "cell phone", 2: "dog"},
                             boxes=boxes)
    dets = results_to_detections(result, "coco", keep={"person", "phone"})
    assert [d.label for d in dets] == ["person", "phone"]
    assert dets[0].source == "coco"
    empty = SimpleNamespace(names={}, boxes=_FakeBoxes([], [], []))
    assert results_to_detections(empty, "ppe") == []


def test_load_yolo_missing_file():
    with pytest.raises(ModelLoadError):
        load_yolo("models/does_not_exist.pt")


def test_tracker_keeps_ids_and_measures_speed():
    tracker = IoUTracker()
    for step in range(6):
        p = person(100 + step * 40, 100, 160 + step * 40, 300)
        tracker.update([p], timestamp=step * 0.2)
    assert p.track_id == 1
    track = tracker.get(1)
    # 40 px every 0.2 s with a 200 px body = 1 body height per second
    assert track.speed() == pytest.approx(1.0, rel=0.05)


def test_tracker_new_and_expired_tracks():
    tracker = IoUTracker(max_age=1.0)
    a = person(0, 0, 50, 100)
    tracker.update([a], 0.0)
    b = person(300, 0, 350, 100)
    tracker.update([b], 0.1)
    assert b.track_id == 2
    tracker.update([], 5.0)
    assert tracker.tracks == {}
