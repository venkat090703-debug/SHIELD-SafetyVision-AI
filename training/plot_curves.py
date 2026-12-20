"""Draw training curves (PNG) from an Ultralytics ``results.csv``.

    python -m training.plot_curves             # reports/training/results.csv

Writes ``reports/training/curves.png``: losses and validation metrics as
two separate panels (different scales never share one axis).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "training"

# validated reference palette (light mode), fixed slot order
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def _panel(ax, df: pd.DataFrame, columns: dict[str, str], title: str):
    for color, (col, label) in zip(COLORS, columns.items()):
        if col not in df:
            continue
        ax.plot(df["epoch"], df[col], color=color, linewidth=2,
                marker="o", markersize=5, label=label)
        ax.annotate(f"{df[col].iloc[-1]:.3f}",
                    (df["epoch"].iloc[-1], df[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel("epoch", color=INK_2)
    ax.set_xticks(df["epoch"])
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.legend(frameon=False, fontsize=9, loc="best")


def plot(csv_path: Path, out: Path) -> Path:
    """Render the two-panel figure and return its path."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110)
    _panel(left, df, {"train/box_loss": "train box loss",
                      "train/cls_loss": "train class loss",
                      "val/box_loss": "val box loss",
                      "val/cls_loss": "val class loss"}, "Losses")
    _panel(right, df, {"metrics/mAP50(B)": "mAP50",
                       "metrics/mAP50-95(B)": "mAP50-95",
                       "metrics/precision(B)": "precision",
                       "metrics/recall(B)": "recall"},
           "Validation metrics (all sources, all classes)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", type=Path, default=REPORT / "results.csv")
    parser.add_argument("--out", type=Path, default=REPORT / "curves.png")
    args = parser.parse_args()
    print(plot(args.csv, args.out))


if __name__ == "__main__":
    main()
