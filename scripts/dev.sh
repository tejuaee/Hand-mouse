#!/usr/bin/env bash
# Entry point for `npm run dev`: sets up the venv on first run, then starts the hand mouse.
# Extra args pass through: npm run dev -- --camera 1
set -euo pipefail
cd "$(dirname "$0")/.."
CORE=../Hand-tracker

if [ ! -d "$CORE" ]; then
  echo "[dev] expected the shared core at $CORE" >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "[dev] creating .venv"
  python3 -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
fi

if ! .venv/bin/python -c "import handtracker, handmouse" 2>/dev/null; then
  echo "[dev] installing dependencies (handtracker from $CORE)"
  .venv/bin/pip install -q -r requirements.txt
  .venv/bin/pip install -q -e .
fi

# The hand model lives in the core project and is shared.
if [ ! -f "$CORE/models/hand_landmarker.task" ]; then
  echo "[dev] downloading hand model into $CORE/models"
  "$CORE/scripts/download_model.sh"
fi

exec .venv/bin/python -m handmouse "$@"
