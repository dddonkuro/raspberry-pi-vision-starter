#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: This starter expects Linux aarch64. Detected: $(uname -m)" >&2
  exit 1
fi

sudo dpkg --configure -a
sudo apt-get update

sudo apt-get install -y \
  curl \
  git \
  build-essential \
  pkg-config \
  python3-dev \
  python3-venv \
  ffmpeg \
  libopenblas-dev \
  liblapack-dev \
  libjpeg-dev \
  libopenjp2-7 \
  libtiff-dev \
  libavcodec-dev \
  libavformat-dev \
  libavutil-dev \
  libswscale-dev \
  libv4l-dev \
  v4l-utils

echo
echo "System packages installed."
echo "Run 'sudo reboot' if the operating system or kernel was upgraded."
