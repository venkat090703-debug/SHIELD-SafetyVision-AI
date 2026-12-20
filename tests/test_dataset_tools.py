"""Dataset preparation helpers."""

import pytest

from training import prepare_dataset as prep

VOC = """<annotation><size><width>200</width><height>100</height></size>
<object><name>helmet</name><bndbox><xmin>10</xmin><ymin>10</ymin>
<xmax>50</xmax><ymax>30</ymax></bndbox></object>
<object><name>head</name><bndbox><xmin>100</xmin><ymin>20</ymin>
<xmax>140</xmax><ymax>60</ymax></bndbox></object>
<object><name>dog</name><bndbox><xmin>1</xmin><ymin>1</ymin>
<xmax>5</xmax><ymax>5</ymax></bndbox></object>
</annotation>"""


def test_voc_to_yolo(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text(VOC)
    rows = prep.voc_to_yolo(xml)
    assert [r[0] for r in rows] == [prep.HARDHAT, prep.NO_HARDHAT]
    assert rows[0][1:] == pytest.approx([0.15, 0.2, 0.2, 0.2])


def test_read_yolo_remaps_and_drops(tmp_path):
    lbl = tmp_path / "a.txt"
    lbl.write_text("0 0.5 0.5 0.1 0.1\n1 0.5 0.5 0.1 0.1\n"
                   "7 0.2 0.2 0.1 0.1\n6 0.5 0.5 0 0.1\n")
    rows = prep.read_yolo(lbl, prep.PPE_MAP)
    # class 1 (gloves) dropped, zero-width box dropped
    assert [r[0] for r in rows] == [prep.HARDHAT, prep.NO_HARDHAT]
    assert prep.read_yolo(tmp_path / "missing.txt") == []


def test_split_is_deterministic_and_balanced():
    names = [f"img{i}" for i in range(2000)]
    splits = [prep.split_of(n) for n in names]
    assert splits == [prep.split_of(n) for n in names]
    share = splits.count("train") / len(splits)
    assert 0.75 < share < 0.85


def test_yolo_iou():
    a = [0.5, 0.5, 0.2, 0.2]
    assert prep.yolo_iou(a, a) == pytest.approx(1.0)
    assert prep.yolo_iou(a, [0.9, 0.9, 0.1, 0.1]) == 0.0


def test_class_order_matches_reference_model():
    assert prep.NAMES[prep.PERSON] == "Person"
    assert len(prep.NAMES) == 10
    assert set(prep.LABELLED["css"]) == set(range(10))
