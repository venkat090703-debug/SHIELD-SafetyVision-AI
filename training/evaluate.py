"""Evaluate detectors on the held-out test images (human labels only).

Each source dataset is scored separately because they label different
classes:

* ``css``    - all 10 classes are labelled -> every class counts
* ``ppe``    - Hardhat, NO-Hardhat, Person, Safety Vest, NO-Safety Vest
* ``helmet`` - Hardhat and NO-Hardhat only

Classes a source does not label are left out of its score (they would
otherwise count every correct detection as a false positive).

Usage::

    python -m training.evaluate                     # fine-tuned vs reference
    python -m training.evaluate --models models/ppe_best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from training.prepare_dataset import LABELLED, NAMES

ROOT = Path(__file__).resolve().parent.parent
MERGED = ROOT / "data" / "merged"
REPORT = ROOT / "reports" / "evaluation.json"


def _subset_yaml(source: str) -> Path:
    """data yaml whose val set is the test images of one source."""
    path = MERGED / f"eval_{source}.yaml"
    path.write_text(yaml.safe_dump({
        "path": MERGED.as_posix(), "train": f"test_{source}.txt",
        "val": f"test_{source}.txt", "names": dict(enumerate(NAMES))}))
    return path


def evaluate_model(weights: Path, imgsz: int = 512) -> dict:
    """Per-source, per-class metrics for one checkpoint."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out: dict = {}
    for source in ("css", "ppe", "helmet"):
        if not (MERGED / f"test_{source}.txt").exists():
            continue
        metrics = model.val(data=str(_subset_yaml(source)), imgsz=imgsz,
                            batch=16, device="cpu", plots=False,
                            verbose=False, split="val",
                            project=str(ROOT / "runs"),
                            name=f"eval_{weights.stem}_{source}",
                            exist_ok=True)
        box = metrics.box
        per_class = {}
        for i, cls in enumerate(box.ap_class_index.tolist()):
            if cls not in LABELLED[source]:
                continue
            p, r, ap50, ap = box.class_result(i)
            per_class[NAMES[cls]] = {"precision": round(float(p), 3),
                                     "recall": round(float(r), 3),
                                     "mAP50": round(float(ap50), 3),
                                     "mAP50_95": round(float(ap), 3)}
        if per_class:
            mean = {k: round(sum(c[k] for c in per_class.values())
                             / len(per_class), 3)
                    for k in ("precision", "recall", "mAP50", "mAP50_95")}
        else:
            mean = {}
        out[source] = {"mean": mean, "per_class": per_class,
                       "speed_ms": {k: round(v, 1)
                                    for k, v in metrics.speed.items()}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPE detectors.")
    parser.add_argument("--models", nargs="*", default=[
        str(ROOT / "models" / "reference_css_yolov8n.pt"),
        str(ROOT / "models" / "ppe_best.pt")])
    parser.add_argument("--imgsz", type=int, default=512)
    args = parser.parse_args()
    report = {}
    for weights in map(Path, args.models):
        if not weights.exists():
            print(f"skip {weights} (missing)")
            continue
        print(f"Evaluating {weights.name} ...")
        report[weights.stem] = evaluate_model(weights, args.imgsz)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    for name, res in report.items():
        for source, r in res.items():
            print(f"{name:28s} {source:7s} {r['mean']}")
    print(f"Saved {REPORT}")


if __name__ == "__main__":
    main()
