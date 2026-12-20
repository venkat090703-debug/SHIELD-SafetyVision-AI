# SafetyVision AI - one image for both the API and the dashboard.
#   docker build -t safetyvision .
#   docker run -p 8000:8000 safetyvision                       # API
#   docker run -p 8501:8501 safetyvision dashboard             # Streamlit
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# OpenCV / video runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY safetyvision ./safetyvision
COPY api ./api
COPY dashboard ./dashboard
COPY config ./config
COPY models ./models
COPY reports ./reports
COPY static ./static
COPY data/samples ./data/samples
COPY app.py ./
COPY .streamlit ./.streamlit
COPY deploy/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && mkdir -p data/snapshots logs

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fs http://localhost:8000/health || curl -fs http://localhost:8501/_stcore/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]
CMD ["api"]
