#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${HOME}/ollama-smart-router"
VENV_DIR="${HOME}/ollama-router-env"

echo "[+] Installing Ollama Smart Router"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[!] python3 is required. Install it first."
  exit 1
fi

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip setuptools wheel
pip install -e .

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
fi

echo
echo "[+] Install complete."
echo
echo "Start router with:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  ollama-smart-router --config config.yaml --host 0.0.0.0 --port 8088"
echo
echo "Then configure Hermes Agent:"
echo "  API base URL: http://localhost:8088/v1"
echo "  API mode: Chat Completions"
echo "  Model name: ollama-smart-router"
