# Deployment guide

Three ways to put SafetyVision AI online, from simplest to most complete.

| Option | What runs | Database | Good for |
|---|---|---|---|
| A. Streamlit Community Cloud | dashboard only | SQLite (resets on restart) | quick public demo link |
| B. Hugging Face Spaces (Docker) | dashboard (or API) | SQLite | public demo with more RAM |
| C. AWS (EC2 + RDS + S3) | API + dashboard via Docker Compose | PostgreSQL (RDS) | the "production" set-up the brief asks for |

> Cloud servers cannot see your laptop webcam. On a cloud deployment use
> sample/uploaded videos, RTSP streams from IP cameras, or the
> *Image Check → Browser camera* tab (the browser sends the photo).

---

## A. Streamlit Community Cloud

1. Push the repo to GitHub (public). Make sure `models/ppe_best.pt` and
   `models/yolov8n.pt` are committed (about 6 MB each; `.gitignore`
   already allows them).
2. On <https://share.streamlit.io> choose **New app**, pick the repo,
   branch `main`, main file `app.py`.
3. *Advanced settings → Python version* 3.11.
4. `packages.txt` (already in the repo) installs `libgl1` for OpenCV.
5. Optional secrets (*Settings → Secrets*) use the same names as
   `.env.example`, e.g.

   ```toml
   SMTP_HOST = "smtp.gmail.com"
   SMTP_USER = "you@gmail.com"
   SMTP_PASSWORD = "app-password"
   ALERT_EMAIL_TO = "supervisor@example.com"
   ```

   Streamlit exposes top-level secrets as environment variables, so no
   code change is needed.

## B. Hugging Face Spaces (Docker)

1. Create a Space → **Docker** → *Blank*.
2. Push this repository to the Space (or connect GitHub).
3. Add to the top of `README.md` in the Space:

   ```yaml
   ---
   title: SafetyVision AI
   sdk: docker
   app_port: 8501
   ---
   ```

4. In the Dockerfile change the last line to `CMD ["dashboard"]`
   (the image runs the API by default).

## C. AWS: EC2 + RDS PostgreSQL + S3

### 1. Storage

```bash
# S3 bucket for violation snapshots
aws s3 mb s3://safetyvision-snapshots-<your-id> --region ap-south-1
```

Create an **RDS PostgreSQL** instance (free tier `db.t4g.micro`), database
name `safety`, and note the endpoint, user and password. Put RDS in the
same VPC as the EC2 instance and allow port 5432 from the EC2 security
group only.

### 2. IAM role for EC2

Create a role with this policy and attach it to the instance (no access
keys on the server):

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:PutObject", "s3:GetObject"],
    "Resource": "arn:aws:s3:::safetyvision-snapshots-<your-id>/*"
  }]
}
```

### 3. EC2 instance

* AMI: Ubuntu 24.04, type `t3.large` (CPU) or `g4dn.xlarge` (GPU, then
  set `DEVICE=0` and use a larger model such as YOLOv8m).
* Security group: 22 (your IP), 8000 and 8501 (or 80/443 behind a load
  balancer / Nginx).

```bash
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git
sudo usermod -aG docker $USER && newgrp docker
git clone https://github.com/<you>/SafetyVision_AI.git && cd SafetyVision_AI
cp .env.example .env
nano .env     # set the values below
```

`.env` on the server:

```dotenv
DATABASE_URL=postgresql+psycopg2://safety:<password>@<rds-endpoint>:5432/safety
S3_BUCKET=safetyvision-snapshots-<your-id>
AWS_DEFAULT_REGION=ap-south-1
API_KEY=<long-random-string>
SMTP_HOST=...           # optional e-mail alerts
```

With RDS, start only the app containers (the compose file's `db` service
is for local/all-in-one use):

```bash
docker compose build
docker compose up -d api dashboard --no-deps
docker compose logs -f api
curl http://localhost:8000/health
```

All-in-one on a single VM (PostgreSQL in a container) is simply
`docker compose up -d --build`.

### 4. Connect cameras

Add each IP camera from the dashboard (*Cameras & Zones*) or the API:

```bash
curl -X POST http://<host>:8000/cameras -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"id":"gate-1","name":"Main gate","source":"rtsp://user:pw@10.0.0.21:554/stream1",
       "zones":[{"name":"Crane area","kind":"restricted",
                 "polygon":[[0.6,0.5],[1,0.5],[1,1],[0.6,1]]}]}'
curl -X POST http://<host>:8000/cameras/gate-1/start -H "X-API-Key: $API_KEY"
```

Live view: `http://<host>:8000/cameras/gate-1/stream` (MJPEG).

### 5. Scaling notes

* One API process shares one model across all cameras; add GPU or more
  instances (each owning a set of cameras) to grow.
* Edge set-up: run the same container on a Jetson / mini-PC at the site
  with `yolov8n`, pointing `DATABASE_URL` and `S3_BUCKET` at the cloud –
  only events and snapshots leave the site, not video.
* Put Nginx or an ALB with HTTPS in front; keep `API_KEY` set.
