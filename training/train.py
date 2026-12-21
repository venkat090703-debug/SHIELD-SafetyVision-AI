"""Fine-tune YOLOv8 on the merged safety dataset (transfer learning).

Default start point is the reference YOLOv8n that ships with the
Construction-Site-Safety dataset (already 100 epochs on that data). It is
fine-tuned on the merged set (CSS + PPE Kit + Safety Helmet) so it also
learns the other datasets' cameras, angles and helmet styles.

To train from the COCO checkpoint instead (classic transfer learning)::

    python -m training.train --weights yolov8n.pt --epochs 50

On a GPU, raise ``--imgsz 640 --batch 32`` and pick ``yolov8s/m`` for the
cloud model, as the brief suggests (n/s for edge, m/l for cloud GPU).

The best checkpoint is copied to ``models/ppe_best.pt`` (what the app
loads) and the training curves to ``reports/training``. To train a
candidate without replacing the live model, pass e.g.
``--output models/ppe_v2.pt --report reports/training_v2``.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "merged" / "data.yaml"
RUNS = ROOT / "runs"


def train(weights: str, epochs: int, imgsz: int, batch: int, device: str,
          workers: int, name: str, patience: int, fraction: float,
          output: Path | None = None, report: Path | None = None) -> Path:
    """Train and return the path of the best checkpoint."""
    from ultralytics import YOLO

    if not DATA.exists():
        raise FileNotFoundError(
            f"{DATA} missing - run `python -m training.prepare_dataset`.")
    model = YOLO(weights)
    start = time.time()
    model.train(
        data=str(DATA), epochs=epochs, imgsz=imgsz, batch=batch,
        device=device, workers=workers, project=str(RUNS), name=name,
        exist_ok=True, patience=patience, fraction=fraction,
        # Fine-tuning: lower start LR, short warm-up, cosine decay.
        optimizer="AdamW", lr0=0.001, lrf=0.1, cos_lr=True,
        warmup_epochs=1.0,
        # Augmentation tuned for CCTV: colour jitter, flips, mosaic;
        # mosaic switched off for the last epoch to settle on real views.
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, fliplr=0.5, mosaic=1.0,
        close_mosaic=1, seed=0, deterministic=False, plots=True,
        verbose=True)
    minutes = (time.time() - start) / 60
    run_dir = RUNS / name
    best = run_dir / "weights" / "best.pt"
    output = output or ROOT / "models" / "ppe_best.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, output)
    report = report or ROOT / "reports" / "training"
    report.mkdir(parents=True, exist_ok=True)
    for file in run_dir.glob("*"):
        if file.suffix in {".png", ".svg", ".jpg", ".csv", ".yaml"}:
            shutil.copy2(file, report / file.name)
    print(f"Training finished in {minutes:.1f} min -> {output}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 (PPE).")
    parser.add_argument("--weights",
                        default=str(ROOT / "models" /
                                    "reference_css_yolov8n.pt"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="ppe_finetune")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="share of the train set to use (quick runs)")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "models" / "ppe_best.pt",
                        help="where to copy the best checkpoint")
    parser.add_argument("--report", type=Path,
                        default=ROOT / "reports" / "training",
                        help="folder for the training plots")
    args = parser.parse_args()
    train(args.weights, args.epochs, args.imgsz, args.batch, args.device,
          args.workers, args.name, args.patience, args.fraction,
          args.output, args.report)


if __name__ == "__main__":
    main()
