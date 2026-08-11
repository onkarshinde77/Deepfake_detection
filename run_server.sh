#!/bin/bash
# run_server.sh — start the DeepScan FastAPI backend
# Usage: bash run_server.sh [port]
PORT=${1:-8000}
export PATH=/home/meow/miniconda3/envs/tfgpu/bin:$PATH
cd /mnt/f/Projects/Deepfake_detection
echo "Starting DeepScan API on port $PORT with Python $(python --version)"
exec uvicorn app:app --host 0.0.0.0 --port "$PORT" --reload --log-level info
