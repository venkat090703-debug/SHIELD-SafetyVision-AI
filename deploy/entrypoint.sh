#!/bin/sh
# Container entrypoint: `api` (default) or `dashboard`.
set -e
case "$1" in
  api)
    exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
    ;;
  dashboard)
    exec streamlit run app.py --server.port "${PORT:-8501}" \
         --server.address 0.0.0.0 --server.headless true
    ;;
  *)
    exec "$@"
    ;;
esac
