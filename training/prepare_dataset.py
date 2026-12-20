"""Merge the three supplied datasets into one YOLO dataset.

Sources (from the brief's Google Drive zip, extracted to ``data/raw``):

=========  =================================  ==========  ==============
key        dataset                            format      images
=========  =================================  ==========  ==============
css        Construction Site Safety (Roboflow) YOLO txt    2,801
ppe        PPE Kit Detection                  YOLO txt    1,426
helmet     Safety Helmet Detection (Kaggle)   Pascal VOC  5,000
=========  =================================  ==========  ==============

All labels are mapped to the **10 Construction-Site-Safety classes, in
their original order**, so the reference YOLOv8n checkpoint shipped with
that dataset can be fine-tuned without changing its detection head.

Different datasets label different things (the helmet set has no vests,
the PPE set has no cones ...). A box that is *not* labelled teaches the
model "this is background", so on the **train split only** the missing
classes are filled with *pseudo-labels* from teacher models:

* COCO YOLOv8n -> ``Person``
* reference CSS YOLOv8n -> every other class the source does not label

Validation and test splits keep only human labels, so metrics stay honest.

Usage::

    python -m training.prepare_dataset              # full merge
    python -m training.prepare_dataset --no-pseudo  # skip teachers
    python -m training.prepare_dataset --helmet-train 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "merged"
REFERENCE_WEIGHTS = (RAW / "css" / "results_yolov8n_100e" / "kaggle" /
                     "working" / "runs" / "detect" / "train" / "weights" /
                     "best.pt")

# Construction-Site-Safety class order (kept as the unified order).
NAMES = ["Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
         "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle"]
HARDHAT, MASK, NO_HARDHAT, NO_MASK, NO_VEST, PERSON, CONE, VEST, \
    MACHINERY, VEHICLE = range(10)

# PPE Kit dataset ids (identified visually, see reports/ppe_classes_*.jpg):
# 0 helmet 1 gloves 2 vest 3 boots 4 goggles 5 none(no vest) 6 Person
# 7 no_helmet 8 no_goggle 9 no_gloves 10 no_boots
PPE_MAP = {0: HARDHAT, 2: VEST, 5: NO_VEST, 6: PERSON, 7: NO_HARDHAT}
HELMET_MAP = {"helmet": HARDHAT, "head": NO_HARDHAT, "person": PERSON}

# Classes each source labels exhaustively (the rest get pseudo-labels).
LABELLED = {
    "css": set(range(10)),
    "ppe": {HARDHAT, VEST, NO_VEST, PERSON, NO_HARDHAT},
    # 'person' exists in the helmet set but is rarely drawn -> pseudo too
    "helmet": {HARDHAT, NO_HARDHAT},
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link (fast, no extra space) or copy if linking fails."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split_of(name: str, val: float = 0.1, test: float = 0.1) -> str:
    """Deterministic train/val/test split from a file-name hash."""
    h = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test:
        return "test"
    if h < test + val:
        return "val"
    return "train"


def read_yolo(path: Path, mapping: dict | None = None) -> list[list[float]]:
    """Read a YOLO label file, optionally remapping class ids."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if mapping is not None:
            if cls not in mapping:
                continue
            cls = mapping[cls]
        x, y, w, h = (float(v) for v in parts[1:5])
        if w <= 0 or h <= 0:
            continue
        rows.append([cls, x, y, w, h])
    return rows


def voc_to_yolo(xml_path: Path) -> list[list[float]]:
    """Pascal VOC XML -> YOLO rows using ``HELMET_MAP``."""
    root = ET.parse(xml_path).getroot()
    width = float(root.findtext("size/width") or 0)
    height = float(root.findtext("size/height") or 0)
    rows = []
    if width <= 0 or height <= 0:
        return rows
    for obj in root.iter("object"):
        cls = HELMET_MAP.get((obj.findtext("name") or "").strip().lower())
        box = obj.find("bndbox")
        if cls is None or box is None:
            continue
        x1, y1 = float(box.findtext("xmin")), float(box.findtext("ymin"))
        x2, y2 = float(box.findtext("xmax")), float(box.findtext("ymax"))
        x1, x2 = max(0, min(x1, x2)), min(width, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(height, max(y1, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        rows.append([cls, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
                     (x2 - x1) / width, (y2 - y1) / height])
    return rows


def write_labels(path: Path, rows: list[list[float]]) -> None:
    """Write YOLO rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n"
        for r in rows))


def yolo_iou(a: list[float], b: list[float]) -> float:
    """IoU of two normalised xywh boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, \
        a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, \
        b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------
# collect (image, labels, split, source) items from each dataset
# --------------------------------------------------------------------------
def collect_css() -> list[dict]:
    """Construction Site Safety: keep its own splits."""
    items = []
    base = RAW / "css" / "css-data"
    for split, out_split in (("train", "train"), ("valid", "val"),
                             ("test", "test")):
        for img in sorted((base / split / "images").glob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = base / split / "labels" / f"{img.stem}.txt"
            items.append({"src": "css", "image": img, "split": out_split,
                          "rows": read_yolo(lbl)})
    return items


def collect_ppe() -> list[dict]:
    """PPE Kit: keep its splits, remap 5 of its 11 classes."""
    items = []
    base = RAW / "ppe" / "data"
    for split in ("train", "val", "test"):
        for img in sorted((base / "images" / split).glob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = base / "labels" / split / f"{img.stem}.txt"
            items.append({"src": "ppe", "image": img, "split": split,
                          "rows": read_yolo(lbl, PPE_MAP)})
    return items


def collect_helmet() -> list[dict]:
    """Safety Helmet: VOC XML, no splits -> 80/10/10 hash split."""
    items = []
    base = RAW / "helmet"
    for xml in sorted((base / "annotations").glob("*.xml")):
        img = base / "images" / f"{xml.stem}.png"
        if not img.exists():
            continue
        items.append({"src": "helmet", "image": img,
                      "split": split_of(xml.stem),
                      "rows": voc_to_yolo(xml)})
    return items


# --------------------------------------------------------------------------
# pseudo-labelling
# --------------------------------------------------------------------------
def pseudo_label(items: list[dict], conf: float = 0.5,
                 batch: int = 16) -> Counter:
    """Add teacher boxes for classes a source does not label (in place)."""
    from ultralytics import YOLO

    teacher = YOLO(str(REFERENCE_WEIGHTS))
    coco = YOLO("yolov8n.pt")
    added: Counter = Counter()
    todo = [it for it in items
            if it["split"] == "train"
            and LABELLED[it["src"]] != set(range(10))]
    start = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        paths = [str(it["image"]) for it in chunk]
        t_res = teacher.predict(paths, conf=conf, imgsz=640, verbose=False)
        c_res = coco.predict(paths, conf=conf, imgsz=640, classes=[0],
                             verbose=False)
        for item, tr, cr in zip(chunk, t_res, c_res):
            missing = set(range(10)) - LABELLED[item["src"]]
            new = []
            for res, from_coco in ((tr, False), (cr, True)):
                if res.boxes is None:
                    continue
                for cls, xywhn in zip(res.boxes.cls.tolist(),
                                      res.boxes.xywhn.tolist()):
                    cls = PERSON if from_coco else int(cls)
                    # people come from the COCO model only (it is better)
                    if cls not in missing or (cls == PERSON and not from_coco):
                        continue
                    row = [cls, *xywhn]
                    if any(r[0] == cls and yolo_iou(r[1:], row[1:]) > 0.5
                           for r in item["rows"] + new):
                        continue
                    new.append(row)
                    added[NAMES[cls]] += 1
            item["rows"].extend(new)
            item["pseudo"] = len(new)
        done = min(i + batch, len(todo))
        if done % (batch * 25) == 0 or done == len(todo):
            rate = done / max(time.time() - start, 1e-6)
            print(f"  pseudo-labelled {done}/{len(todo)} "
                  f"({rate:.1f} img/s)", flush=True)
    return added


# --------------------------------------------------------------------------
def build(helmet_train: int | None, use_pseudo: bool, seed: int = 0) -> dict:
    """Run the whole merge and write ``data/merged``."""
    print("Collecting sources ...")
    items = collect_css() + collect_ppe() + collect_helmet()
    rng = random.Random(seed)
    if helmet_train is not None:
        helmet_tr = [it for it in items
                     if it["src"] == "helmet" and it["split"] == "train"]
        rng.shuffle(helmet_tr)
        drop = {id(it) for it in helmet_tr[helmet_train:]}
        items = [it for it in items if id(it) not in drop]
    # Images with no usable label at all are kept only for css (true
    # background images); for other sources an empty file usually means
    # every object was of a dropped class.
    items = [it for it in items if it["rows"] or it["src"] == "css"]

    pseudo_counts: Counter = Counter()
    if use_pseudo:
        print("Pseudo-labelling missing classes (train split only) ...")
        pseudo_counts = pseudo_label(items)

    if OUT.exists():
        shutil.rmtree(OUT)
    lists: dict[str, list[str]] = {}
    class_counts = {s: Counter() for s in ("train", "val", "test")}
    image_counts: Counter = Counter()
    for idx, item in enumerate(items):
        split, src = item["split"], item["src"]
        stem = f"{src}_{idx:05d}"
        suffix = item["image"].suffix.lower()
        img_dst = OUT / "images" / split / f"{stem}{suffix}"
        link_or_copy(item["image"], img_dst)
        write_labels(OUT / "labels" / split / f"{stem}.txt", item["rows"])
        lists.setdefault(f"{split}_{src}", []).append(
            img_dst.relative_to(OUT).as_posix())
        image_counts[f"{split}/{src}"] += 1
        for row in item["rows"]:
            class_counts[split][NAMES[int(row[0])]] += 1

    # Per-source lists let us evaluate each dataset separately.
    for key, paths in lists.items():
        (OUT / f"{key}.txt").write_text(
            "\n".join(f"./{p}" for p in paths) + "\n")
    data_yaml = {"path": OUT.as_posix(), "train": "images/train",
                 "val": "images/val", "test": "images/test",
                 "names": dict(enumerate(NAMES))}
    import yaml
    (OUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    manifest = {"images": dict(sorted(image_counts.items())),
                "class_counts": {k: dict(v.most_common())
                                 for k, v in class_counts.items()},
                "pseudo_labels_added": dict(pseudo_counts.most_common()),
                "names": NAMES}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--helmet-train", type=int, default=None,
                        help="cap helmet-dataset train images (CPU budget)")
    parser.add_argument("--no-pseudo", action="store_true",
                        help="skip teacher pseudo-labelling")
    args = parser.parse_args()
    build(args.helmet_train, not args.no_pseudo)


if __name__ == "__main__":
    main()
