# 🛡️ SHIELD SafetyVision AI — Real-Time Vision AI Safety Monitoring

**SHIELD** = **S**afety **H**azard **I**dentification & **E**quipment **L**ive **D**etection.
(The Python package keeps its original name, `safetyvision`.)

**Live demo:** https://venkat090703-debug-shield-safetyvision-ai-app-4dktii.streamlit.app/

Detects **safety violations in live camera feeds**: no helmet, no safety
vest, mobile-phone use, restricted-area entry and unsafe behaviour (running,
person down, crowding). It uses a fine-tuned **YOLOv8**, **OpenCV**, a
configurable **rule engine**, **alerts** (dashboard / log / email / SMS /
webhook), a **FastAPI** backend, a **Streamlit** dashboard and
**SQLite / PostgreSQL + S3** storage. It is ready for Docker and AWS.

*GUVI × HCL final project — Deep Learning · Computer Vision · Industrial
Safety.*

---

## Features

| | |
|---|---|
| **PPE detection** | helmet / no-helmet, vest / no-vest, person (+ mask, cone, machinery, vehicle) using a YOLOv8n fine-tuned on 3 merged datasets |
| **Phone detection** | COCO YOLOv8n `cell phone`, linked to the person holding it |
| **Zones** | per-camera `restricted` and `phone_free` polygons (normalised coordinates) |
| **Behaviour** | IoU + distance tracker → running speed, person-down (fall) shape, crowding |
| **Rule engine** | policies in `config/policies.yaml`: severity, thresholds, on/off per camera |
| **Anti-spam** | tracking ids, 2-frame debounce, 30 s cooldown per person and violation |
| **Inputs** | webcam, RTSP/HTTP IP cameras, video files; stream probing, auto-reconnect, newest-frame-only reader threads |
| **Preprocessing** | resize, auto-brightness (gamma), CLAHE contrast, denoise |
| **Alerts** | dashboard toasts and feed, JSON-lines compliance log, SMTP email with snapshot, Twilio SMS, Slack/Teams webhook |
| **Storage** | SQLAlchemy (SQLite default, PostgreSQL via `DATABASE_URL`), annotated snapshots locally or on Amazon S3 |
| **API** | FastAPI: cameras CRUD, start/stop, **MJPEG live stream**, image detection, history, CSV export, stats, alerts, optional API key |
| **Dashboard** | Cyber-HUD theme (Orbitron / Exo 2 / JetBrains Mono, one colour and background diagram per page, mobile layout, "taking longer than usual" notices, review tips on hover / tap). Command Center home, Live Monitor, Camera Wall (multi-camera), Image Scan (upload / browser camera), Violations (snapshots, acknowledge, export), Analytics, Cameras & Zones, Model & System, About |
| **Quality** | modular package, docstrings, PEP 8 enforced with `ruff`, 78 pytest tests, Docker, CI-ready |

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        A1[Webcam] & A2[RTSP IP camera] & A3[Video file]
    end
    A1 & A2 & A3 --> B[FrameReader<br/>probe · reconnect · newest frame]
    B --> C[Preprocessor<br/>resize · gamma · CLAHE · denoise]
    C --> D1[PPE YOLOv8n<br/>fine-tuned]
    C --> D2[COCO YOLOv8n<br/>phone · person]
    D1 & D2 --> E[Canonical labels<br/>+ person tracker]
    E --> F[Rule engine<br/>policies.yaml · zones]
    F --> G[Debounce + cooldown]
    G --> H1[(SQLite / PostgreSQL)]
    G --> H2[(Snapshots<br/>local / S3)]
    G --> I[Alerts<br/>dashboard · log · email · SMS · webhook]
    H1 & H2 --> J[FastAPI<br/>REST + MJPEG]
    H1 & H2 & I --> K[Streamlit dashboard]
```

The core package (`safetyvision/`) never imports Streamlit or FastAPI.
`services.py` wires the blocks together, and the API, dashboard, CLI and
notebook all reuse the same `MonitoringPipeline`.

## Dataset

Source: the Google Drive zip given in the brief (1.6 GB). It holds three
datasets:

| Dataset | Format | Images | Used classes |
|---|---|---|---|
| Construction Site Safety (Roboflow, CC BY 4.0) | YOLO | 2,801 | all 10 |
| PPE Kit Detection | YOLO (no names file; ids identified visually, see `reports/ppe_classes_*.jpg`) | 1,426 | helmet, vest, no-vest, person, no-helmet |
| Safety Helmet Detection (Kaggle) | Pascal VOC | 5,000 | helmet, head → no-helmet, person |

**Coverage:** the data covers people, helmets and vests well. No dataset
labels **phones**, **restricted areas** or **behaviour**, so this project
uses a pretrained COCO model for phones, configurable zones for restricted
areas, and tracking-based rules for behaviour.

The datasets are merged into the 10 Construction-Site-Safety classes by
`training/prepare_dataset.py`. Each dataset labels different classes, so
the **missing classes are pseudo-labelled on training images only** by
teacher models (COCO YOLOv8n for persons, the reference CSS model for the
rest). Validation and test images keep only human labels.

| split | CSS | PPE | Helmet | total |
|---|---|---|---|---|
| train | 2,605 | 1,129 | 3,992 | 7,726 |
| val | 114 | 143 | 498 | 755 |
| test | 82 | 141 | 510 | 733 |

Raw data is not stored in the repo; download it from the brief's link and
extract to `data/raw/{css,ppe,helmet}`.

## Results

**Training.** Two rounds of YOLOv8n fine-tuning on a 4-core CPU, 5 epochs
each at 512 px:

1. **v1** (now `models/ppe_v1.pt`): from the shipped Construction-Site-Safety
   reference weights, helmet train set capped at 1,000 images (4,734 train
   images, 208 min).
2. **v2** (`models/ppe_best.pt`, **the app default**): continued from v1 on
   the full merged set (7,726 train images, 523 min). Validation mAP50 per
   epoch: 0.453 → 0.439 → 0.504 → 0.500 → 0.518
   (`reports/training/curves.png`, made by `python -m training.plot_curves`;
   v1's plots are in `reports/training_v1/`).

Held-out **test** images, scored only on human labels and only on the classes each source labels (`python -m training.evaluate`, `reports/evaluation.json`).

| model | test set | precision | recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| reference | Construction Site Safety (10 classes) | 0.871 | 0.669 | 0.728 | 0.440 |
| v1 | Construction Site Safety (10 classes) | 0.854 | 0.617 | 0.681 | 0.365 |
| **v2 (default)** | Construction Site Safety (10 classes) | 0.801 | 0.603 | 0.651 | 0.349 |
| reference | PPE Kit (helmet / vest / person) | 0.630 | 0.521 | 0.508 | 0.215 |
| v1 | PPE Kit (helmet / vest / person) | 0.620 | 0.565 | 0.563 | 0.280 |
| **v2 (default)** | PPE Kit (helmet / vest / person) | 0.601 | 0.572 | 0.566 | 0.282 |
| reference | Safety Helmet (helmet / no-helmet) | 0.330 | 0.248 | 0.192 | 0.041 |
| v1 | Safety Helmet (helmet / no-helmet) | 0.879 | 0.727 | 0.820 | 0.480 |
| **v2 (default)** | Safety Helmet (helmet / no-helmet) | 0.924 | 0.808 | 0.892 | 0.553 |

Key classes (mAP50):

| test set | class | reference | v1 | v2 |
|---|---|---:|---:|---:|
| helmet | Hardhat | 0.347 | 0.846 | 0.906 |
| helmet | NO-Hardhat | 0.038 | 0.793 | 0.878 |
| ppe | Hardhat | 0.788 | 0.894 | 0.885 |
| ppe | Safety Vest | 0.768 | 0.868 | 0.870 |
| ppe | NO-Hardhat | 0.117 | 0.138 | 0.127 |
| css | Hardhat | 0.863 | 0.839 | 0.722 |
| css | NO-Hardhat | 0.607 | 0.500 | 0.423 |
| css | Safety Vest | 0.880 | 0.846 | 0.818 |
| css | NO-Safety Vest | 0.791 | 0.672 | 0.660 |
| css | Person | 0.824 | 0.804 | 0.797 |

**Reading the numbers.**

- Fine-tuning helps most on the **Safety Helmet** images (bare heads in
  crowds, the photos most unlike the reference training data): no-helmet
  mAP50 went 0.04 → 0.79 (v1) → 0.88 (v2). This is the largest test set.
- On the **PPE Kit** set v1 and v2 are about equal, both well above the
  reference (vest 0.77 → 0.87).
- Each round loses a little on the reference model's own **CSS** test set
  (mAP50 0.728 → 0.681 → 0.651), most of it on CSS hardhat / no-hardhat.
  More helmet-set images pull the model towards that set's style of head
  box. v2 is the default because missing hard hats are the most common
  violation and it scores best on 2 of 3 sets. Switch with
  `PPE_MODEL_PATH=models/ppe_v1.pt` or `models/reference_css_yolov8n.pt`.
- PPE Kit `NO-Hardhat` stays low (about 0.13): that dataset boxes the whole
  face, while the others box the head, so the labels disagree.
- Inference: about 66 ms per 512 px image on CPU. The full pipeline (PPE
  model, COCO phone model, rules and drawing) runs at 4–6 frames per
  second per camera.

**Demo runs** (recorded with v1; `python -m scripts.run_monitor --camera cam-0X --output
reports/demo_*.mp4`, with the clips from the brief):

| camera | frames | fps | confirmed events |
|---|---:|---:|---|
| cam-01 Excavation Site | 216 | 5.3 | restricted area entry 1, no vest 1 |
| cam-02 Road Works | 400 | 6.2 | no vest 3 |
| cam-03 PPE Training Clip | 609 | 6.3 | no vest 10, phone use 2 |

The annotated MP4s are written to `reports/` but are not stored in git
(size). The two `data/samples/test_helmet_*.png` images were picked from
the helmet test split as examples where the model's no-helmet count
matched the labels. They show the feature working; they are not a random
sample. The numbers in the tables above are.

## Quick start

```bash
git clone https://github.com/<you>/SafetyVision_AI.git
cd SafetyVision_AI
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # optional (email / SMS / PostgreSQL / S3)

streamlit run app.py            # dashboard  -> http://localhost:8501
uvicorn api.main:app --port 8000   # REST API -> http://localhost:8000/docs
```

The trained weights (`models/ppe_best.pt`, `models/yolov8n.pt`) and three
demo videos (`data/samples/`) are in the repo, so this works right after
cloning. Windows helpers: `run_app.ps1`, `run_api.ps1`, `run_tests.ps1`.
Linux/macOS: `run_all.sh`.

### Workflow — reproduce everything

```bash
# 1. data: extract the brief's zip to data/raw/{css,ppe,helmet}, then
python -m training.prepare_dataset --helmet-train 1000   # merge + pseudo-labels
# 2. train (transfer learning from the reference YOLOv8n)
python -m training.train --epochs 5 --imgsz 512          # GPU: --epochs 50 --imgsz 640
# 3. evaluate on held-out test images (per source, human labels only)
python -m training.evaluate
# 4. run
streamlit run app.py
python -m scripts.run_monitor --source data/samples/hardhat.mp4 --output reports/demo.mp4
# 5. notebook walkthrough
python -m scripts.run_notebook
# 6. quality gate
ruff check . && pytest
```

### Docker / cloud

```bash
docker compose up --build     # PostgreSQL + API (:8000) + dashboard (:8501)
```

AWS (EC2 + RDS PostgreSQL + S3), Streamlit Community Cloud and Hugging Face
Spaces are covered step by step in [`deploy/DEPLOYMENT.md`](deploy/DEPLOYMENT.md).

## Using it

1. **Cameras & Zones**: add a camera (webcam `0`, `rtsp://…` or a file),
   draw zones as JSON polygons with a live preview, and choose its rules.
2. **Live Monitor**: run one feed and watch annotated video, FPS, current
   violations and alert cards.
3. **Camera Wall**: run all cameras at once.
4. **Image Scan**: check uploaded photos or a browser-camera snapshot.
5. **Violations**: filter the history, view snapshots, mark items as
   reviewed and export CSV for audits.
6. **Analytics**: see counts by type, camera, severity and time.
7. **Model & System**: see test metrics, training curves, dataset stats and
   the active policy.

### REST API (selection)

| Method | Path | |
|---|---|---|
| GET | `/health` | status, model, db, alert channels |
| GET/POST/DELETE | `/cameras`, `/cameras/{id}` | manage cameras and zones |
| POST | `/cameras/{id}/start`, `/stop` | background monitoring |
| GET | `/cameras/{id}/stream` | MJPEG live stream |
| POST | `/detect/image` | detections + violations + annotated image |
| GET | `/violations`, `/violations/export.csv`, `/stats`, `/alerts` | history and analytics |
| POST | `/violations/{id}/ack` | acknowledge |

### Configuration

All settings are environment variables (see `.env.example`): model paths
and thresholds, `DATABASE_URL`, `S3_BUCKET`, `ALERT_COOLDOWN_S`, SMTP,
Twilio, webhook and `API_KEY`. Safety rules live in
`config/policies.yaml`; demo cameras and zones live in
`config/cameras.yaml`.

## Project structure

```
app.py                Streamlit entry (page router)
dashboard/            dashboard pages (live, wall, image_check, history, analytics, cameras, system)
api/main.py           FastAPI backend
safetyvision/         core package
  video/              ingest.py (sources, FrameReader), preprocess.py
  detection/          labels.py, detector.py, tracker.py, types.py
  rules/              policy.py, zones.py, engine.py
  alerts/             channels.py, manager.py
  storage/            db.py (SQLAlchemy), snapshots.py (local / S3)
  pipeline.py         per-frame processing
  cameras.py          multi-camera worker threads
  services.py         dependency wiring
training/             prepare_dataset.py, train.py, evaluate.py
scripts/              run_monitor.py (CLI), make_notebook.py, run_notebook.py
notebooks/            SafetyVision_Demo.ipynb
config/               policies.yaml, cameras.yaml
models/               ppe_best.pt (v2), ppe_v1.pt, yolov8n.pt, reference_css_yolov8n.pt
reports/              evaluation.json, training curves, class identification
tests/                pytest suite (fake detector; no model needed)
deploy/               DEPLOYMENT.md, entrypoint.sh
Dockerfile, docker-compose.yml, requirements*.txt, pyproject.toml
```

## Tools and libraries

Python 3.10+ · PyTorch · Ultralytics YOLOv8 · OpenCV · NumPy / pandas ·
Streamlit · Plotly · FastAPI / Uvicorn · SQLAlchemy · PostgreSQL (psycopg2)
· boto3 (S3) · requests (Twilio / webhooks) · pytest · ruff (PEP 8) ·
Docker.

## Limitations

- **Frame rate on CPU:** about 2–5 processed frames per second per camera
  with both models. A GPU or ONNX/TensorRT export is needed for 25+ fps.
- **Short training:** 5 epochs on CPU. A longer run on a GPU with YOLOv8s
  would improve accuracy.
- **Phones:** detected by a general COCO model, so small or distant phones
  can be missed.
- **Behaviour rules:** heuristics on box motion and shape, not a learned
  action model.
- **Public roads:** in the Road Works clip, passing motorcyclists and
  pedestrians are also flagged "no vest". Limit the rules to work zones,
  or turn them off per camera, on such feeds.
- **Missing-PPE inference** (no helmet box near a person's head ⇒ "no
  helmet") is off by default, because it flags people whose helmet the
  model missed. Only explicit `NO-Hardhat` / `NO-Safety Vest` detections
  raise violations. Enable it with `infer_missing: true` in
  `config/policies.yaml`.

## License and credits

Code: MIT. Datasets keep their own licences (Construction Site Safety:
Roboflow Universe, CC BY 4.0; Safety Helmet and PPE Kit: Kaggle). Demo
videos come from the Construction Site Safety dataset package.
