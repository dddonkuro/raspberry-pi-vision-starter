# Raspberry Pi Vision Starter

A reusable, GitHub-ready starter project for a **Raspberry Pi 4**, **64-bit Raspberry Pi OS/Linux ARM64**, and **Python 3.11**.

It supports:

- USB webcams through Video4Linux
- RTSP/IP cameras through OpenCV and FFmpeg
- Headless OpenCV
- Ultralytics YOLO detection
- Ultralytics ByteTrack tracking
- Environment-based configuration
- Dependency and hardware verification
- An optional NCNN export path for faster ARM inference

## Why this starter uses pinned versions

A Raspberry Pi 4 can terminate some newer PyTorch ARM64 builds with exit code `132` (`SIGILL`, illegal instruction). This starter pins:

```text
Python       3.11
PyTorch      2.3.1
TorchVision  0.18.1
NumPy        1.26.4
OpenCV       4.10.0.84 headless
Pillow       10.4.0
```

Ultralytics is installed separately with `--no-deps` so it does not replace the pinned PyTorch stack or install regular `opencv-python` alongside the headless package.

> This starter intentionally excludes Moondream. Moondream 1.1.0 pulls a newer Torch range that conflicts with the Pi 4-compatible Torch pin. Run Moondream as a separate service on a stronger host and send selected frames to it.

## 1. Verify the operating system

```bash
uname -m
getconf LONG_BIT
cat /etc/os-release
```

Expected architecture:

```text
aarch64
64
```

## 2. Clone or extract the project

```bash
cd ~
git clone <repository-url> raspberry-pi-vision-starter
cd raspberry-pi-vision-starter
```

For a downloaded ZIP, extract it and `cd` into the directory.

## 3. Run system setup

```bash
chmod +x scripts/*.sh
./scripts/install_system_packages.sh
```

Reboot when the OS upgrade requests it:

```bash
sudo reboot
```

## 4. Install the Python environment

```bash
./scripts/bootstrap.sh
```

The bootstrap script:

1. Installs `uv` when missing.
2. Installs and pins Python 3.11.
3. Creates `.venv`.
4. Installs the pinned base dependencies.
5. Installs Ultralytics without allowing it to replace the pins.
6. Runs environment checks.

## 5. Configure the camera

```bash
cp .env.example .env
nano .env
```

### USB camera

```dotenv
CAMERA_TYPE=usb
USB_DEVICE=0
```

### RTSP camera

```dotenv
CAMERA_TYPE=rtsp
RTSP_URL=rtsp://username:password@camera-address:554/stream
```

Protect credentials:

```bash
chmod 600 .env
```

## 6. Verify the installation

```bash
uv run python scripts/verify_environment.py
```

A successful PyTorch test must print a tensor and finish with exit code `0`.

## 7. Test the camera

```bash
uv run vision-ai camera-test
```

The test reads a frame and writes it to:

```text
artifacts/camera-test.jpg
```

Headless OpenCV does not provide `cv2.imshow()`, so writing a test image is the portable validation method.

## 8. Run detection

```bash
uv run vision-ai detect
```

Stop with `Ctrl+C`.

## 9. Run multi-object tracking

```bash
uv run vision-ai track
```

The tracker logs class names, confidence values, and persistent track IDs. ByteTrack is included in Ultralytics; no separate ByteTrack package is required.

## 10. Export a model to NCNN

After ordinary YOLO inference works:

```bash
uv run vision-ai export-ncnn
```

Set the exported directory as `YOLO_MODEL` in `.env`, for example:

```dotenv
YOLO_MODEL=yolo11n_ncnn_model
```

## Dependency maintenance

Do not run an unrestricted command such as:

```bash
uv add ultralytics
```

That can re-resolve and upgrade PyTorch. Use the supplied bootstrap script or:

```bash
uv sync
uv pip install --no-deps "ultralytics==8.3.40"
```

Check versions without importing native modules:

```bash
uv pip show torch torchvision ultralytics opencv-python-headless
```

## Project structure

```text
.
├── src/vision_ai/
│   ├── camera.py
│   ├── cli.py
│   ├── config.py
│   ├── detector.py
│   └── logging_config.py
├── scripts/
│   ├── bootstrap.sh
│   ├── install_system_packages.sh
│   └── verify_environment.py
├── models/
├── artifacts/
├── .env.example
├── .python-version
├── pyproject.toml
└── README.md
```

## Sharing with peers

Commit these files:

```text
.python-version
pyproject.toml
uv.lock
src/
scripts/
README.md
LICENSE
.env.example
```

Never commit `.env`, `.venv`, RTSP credentials, or downloaded model files.
