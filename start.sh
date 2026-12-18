#!/bin/bash
# Runs the API (internal, port 8000) and the dashboard (public, $PORT or 8501).
# If either process dies the container exits, so the platform restarts it.
set -e
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
streamlit run frontend/app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0 &
wait -n
exit $?
