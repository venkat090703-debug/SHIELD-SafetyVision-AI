"""Build ``notebooks/SafetyVision_Demo.ipynb`` (the project "in action").

    python -m scripts.make_notebook
    python -m scripts.run_notebook      # execute it with the project venv
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "SafetyVision_Demo.ipynb"

CELLS: list[tuple[str, str]] = [
    ("md", """# SafetyVision AI — project walkthrough

Real-time Vision AI safety monitoring: PPE (helmet / vest), mobile phones,
restricted zones and unsafe behaviour from camera feeds.

This notebook runs every functional block of the project in order:

1. Dataset — what the merged training data looks like
2. Preprocessing — OpenCV image-quality steps
3. Detection — fine-tuned YOLOv8 + COCO YOLOv8n (phones)
4. Rule engine — turning boxes into safety violations
5. Full pipeline on a video — tracking, debouncing, storage, alerts
6. Model evaluation — test-set metrics
7. Audit data — what supervisors see in the dashboard / API"""),
    ("code", """import os, sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
# Keep the notebook's demo data separate from the app database.
os.environ["DATABASE_URL"] = f"sqlite:///{(ROOT / 'data' / 'notebook.db').as_posix()}"
import cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["figure.dpi"] = 90
def show(img, title="", size=(11, 6)):
    plt.figure(figsize=size); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title); plt.axis("off"); plt.show()
print("project root:", ROOT)"""),
    ("md", """## 1. Dataset

Three datasets from the brief's Google Drive link were merged by
`training/prepare_dataset.py` into the 10 Construction-Site-Safety classes.
Classes a source does not label were filled with teacher pseudo-labels on
the **train split only**."""),
    ("code", """manifest = json.loads(Path("data/merged/manifest.json").read_text())
display(pd.Series(manifest["images"], name="images").to_frame())
display(pd.DataFrame(manifest["class_counts"]).fillna(0).astype(int))
pd.Series(manifest["pseudo_labels_added"], name="pseudo boxes (train)")"""),
    ("md", """## 2. Preprocessing

`Preprocessor` resizes, fixes brightness (gamma), optionally boosts local
contrast (CLAHE) and denoises. Below: a frame darkened to simulate a night
feed, then repaired."""),
    ("code", """from safetyvision.video.preprocess import Preprocessor, mean_brightness
img = cv2.imread("data/samples/construction-safety.jpg")
dark = (img * 0.25).astype(np.uint8)
fixed = Preprocessor(max_width=1024, brightness=True, clahe=True)(dark)
print(f"brightness: original {mean_brightness(img):.0f}, dark {mean_brightness(dark):.0f}, fixed {mean_brightness(fixed):.0f}")
show(np.hstack([dark, fixed]), "dark input  |  preprocessed", (14, 5))"""),
    ("md", """## 3. Detection

Two models run on each frame and their labels are mapped to one canonical
vocabulary (`helmet`, `no_helmet`, `vest`, `no_vest`, `person`, `phone` …)."""),
    ("code", """from safetyvision.services import get_services
svc = get_services()
det = svc.detector
print("PPE classes:", det.ppe_classes)
for name in ["construction-safety.jpg", "test_helmet_0.png", "test_helmet_1.png"]:
    frame = cv2.imread(f"data/samples/{name}")
    dets = det.detect(frame)
    print(name, f"{det.last_latency_ms:.0f} ms",
          pd.Series([d.label for d in dets]).value_counts().to_dict())"""),
    ("md", """## 4. Rule engine

Rules come from `config/policies.yaml`: explicit *no-helmet / no-vest*
boxes, people with no helmet on their head, phones held by people or used
in phone-free zones, feet inside restricted zones, running (tracked speed),
person down (box aspect) and crowding."""),
    ("code", """from safetyvision.rules.zones import CameraConfig, Zone
cam = CameraConfig("demo", "Demo camera", "image", zones=[
    Zone("Machinery area", "restricted", [(0.0, 0.55), (0.35, 0.55), (0.35, 1.0), (0.0, 1.0)])])
pipe = svc.make_pipeline(cam)
for name in ["construction-safety.jpg", "test_helmet_0.png", "test_helmet_1.png"]:
    r = pipe.process(cv2.imread(f"data/samples/{name}"), debounce=False, record=False)
    display(pd.DataFrame([v.to_dict() for v in r.violations])[["title", "severity", "message", "confidence"]]
            if r.violations else "no violations")
    show(r.annotated, name)"""),
    ("md", """## 5. Full pipeline on a video

Frames are tracked, violations must repeat on 2 frames within 3 s
(debounce), and each violation key is stored / alerted once per cooldown
period with an annotated snapshot."""),
    ("code", """from safetyvision.video.ingest import iter_frames, probe_source
svc.db.clear()
cam = svc.camera("cam-01") or CameraConfig("cam-01", "Site Gate", "data/samples/hardhat.mp4")
print(probe_source(cam.source))
pipe = svc.make_pipeline(cam)
info = probe_source(cam.source)
last, t0 = None, time.time()
for i, frame in iter_frames(cam.source, frame_skip=3, max_frames=60):
    last = pipe.process(frame, timestamp=t0 + i / info.fps)   # video timeline
    for e in last.new_events:
        print(f"frame {i:4d}: {e['severity']:8s} {e['title']} — {e['message']}")
print(f"{pipe.frames_processed} frames, {pipe.total_events} events")
show(last.annotated, "last processed frame")"""),
    ("md", "## 6. Model evaluation (held-out test images, human labels only)"),
    ("code", """report = json.loads(Path("reports/evaluation.json").read_text())
rows = [{"model": m, "test set": s, **r["mean"]} for m, src in report.items() for s, r in src.items()]
pd.DataFrame(rows)"""),
    ("code", """from IPython.display import Image
Image("reports/training/curves.png")"""),
    ("md", "## 7. Audit data"),
    ("code", """svc.alerts.shutdown()
display(pd.DataFrame(svc.db.query_violations())[["created_at", "camera_id", "type", "severity", "message", "snapshot"]].head(10))
svc.db.stats()"""),
    ("md", """**Next:** `streamlit run app.py` for the dashboard and
`uvicorn api.main:app` for the REST API (`/docs`)."""),
]


def build() -> Path:
    """Write the notebook file."""
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md"
                else nbf.v4.new_code_cell(src) for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3",
                                 "display_name": "Python 3",
                                 "language": "python"}
    OUT.parent.mkdir(exist_ok=True)
    nbf.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    print(build())
