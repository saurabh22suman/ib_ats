#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
REQ_FILE="$PROJECT_DIR/requirements.txt"
APP_FILE="$PROJECT_DIR/app.py"
MODEL_CACHE_DIR="$PROJECT_DIR/.model_cache"
MODEL_NAME="all-MiniLM-L6-v2"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: $PYTHON_BIN is required but not found in PATH." >&2
  exit 1
fi

if [ ! -f "$REQ_FILE" ]; then
  echo "Error: requirements file not found at $REQ_FILE" >&2
  exit 1
fi

if [ ! -f "$APP_FILE" ]; then
  echo "Error: app entrypoint not found at $APP_FILE" >&2
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip
python -m pip install -r "$REQ_FILE"

mkdir -p "$MODEL_CACHE_DIR"
export PROJECT_DIR MODEL_CACHE_DIR MODEL_NAME
export IB_ATS_MODEL_CACHE_DIR="$MODEL_CACHE_DIR"
export HF_HOME="$MODEL_CACHE_DIR"
export SENTENCE_TRANSFORMERS_HOME="$MODEL_CACHE_DIR"

python - <<'PY'
import os
from sentence_transformers import SentenceTransformer

model_name = os.environ["MODEL_NAME"]
cache_dir = os.environ["MODEL_CACHE_DIR"]

try:
    SentenceTransformer(model_name, cache_folder=cache_dir, local_files_only=True)
    print("Model cache found.")
except Exception:
    print("Model cache missing. Downloading model to local cache...")
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    SentenceTransformer(model_name, cache_folder=cache_dir, local_files_only=False)
    print("Model download complete.")
PY

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

exec python -m streamlit run "$APP_FILE" --server.address localhost --server.port 8501
