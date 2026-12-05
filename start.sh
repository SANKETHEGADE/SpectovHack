#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ ! -d "$ROOT_DIR/frontend/node_modules" ]; then
  echo "Installing frontend dependencies..."
  (cd "$ROOT_DIR/frontend" && npm install)
fi

echo "Starting MemoryMesh FastAPI backend on http://127.0.0.1:8000 ..."
python3 -m uvicorn app:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cleanup() {
  if kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" || true
  fi
}
trap cleanup EXIT INT TERM

sleep 2
echo "Starting MemoryMesh React UI on http://localhost:5173 ..."
cd "$ROOT_DIR/frontend"
npm run dev
