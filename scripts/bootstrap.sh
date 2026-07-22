#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: This bootstrap targets Linux aarch64." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "Using uv: $(command -v uv)"
uv --version

uv python install 3.11

# The project already declares Python 3.11, so this pin will be accepted.
uv python pin 3.11

rm -rf .venv
uv sync --python 3.11

# Install Ultralytics without dependency resolution. Its required runtime
# dependencies are deliberately pinned in pyproject.toml.
uv pip install "lap>=0.5.12,<0.6"
uv pip install --no-deps "ultralytics==8.3.40"

echo
echo "Installed package metadata:"
uv pip show torch torchvision ultralytics opencv-python-headless

echo
uv run --no-sync python scripts/verify_environment.py
