#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
REQ_FILE="$PROJECT_DIR/requirements.txt"
APP_FILE="$PROJECT_DIR/app.py"
MODEL_CACHE_DIR="$PROJECT_DIR/.model_cache"
MODEL_NAME="all-MiniLM-L6-v2"

# ── Detect OS ───────────────────────────────────────────────────────
IS_WINDOWS=false
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) IS_WINDOWS=true ;;
esac

# ── Resolve Python binary ───────────────────────────────────────────
if [ -z "${PYTHON_BIN:-}" ]; then
  if $IS_WINDOWS; then
    # Git Bash on Windows: prefer 'python' (py launcher) over 'python3'
    PYTHON_BIN="python"
  else
    PYTHON_BIN="python3"
  fi
fi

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

# ── Create virtual environment if needed ────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtual environment..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# ── Activate venv (cross-platform) ─────────────────────────────────
if $IS_WINDOWS; then
  # Git Bash / MSYS / MINGW uses Scripts/ not bin/
  # shellcheck disable=SC1091
  source "$VENV_DIR/Scripts/activate"
else
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

python -m pip install --upgrade pip --quiet
python -m pip install -r "$REQ_FILE" --quiet

# ── Environment variables ──────────────────────────────────────────
mkdir -p "$MODEL_CACHE_DIR"
export PROJECT_DIR MODEL_CACHE_DIR MODEL_NAME
export IB_ATS_MODEL_CACHE_DIR="$MODEL_CACHE_DIR"
export HF_HOME="$MODEL_CACHE_DIR"
export SENTENCE_TRANSFORMERS_HOME="$MODEL_CACHE_DIR"

# Fix Windows DLL conflicts (PyMuPDF + numpy/torch share OpenMP)
export KMP_DUPLICATE_LIB_OK=TRUE

# ── Download model if not cached ───────────────────────────────────
python - <<'PY'
import os

# On Windows, pre-import fitz BEFORE torch/numpy to avoid DLL conflicts
import sys
if sys.platform == "win32":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    try:
        import fitz  # noqa: F401  — force early DLL load
    except ImportError:
        pass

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

echo ""
echo "Starting ATS Scanner on http://localhost:8501"
echo ""

python -m streamlit run "$APP_FILE" --server.address localhost --server.port 8501
