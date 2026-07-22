from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path


EXPECTED_MACHINE = "aarch64"
EXPECTED_PYTHON = (3, 11)


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def main() -> int:
    print("=== Platform ===")
    print(f"System:       {platform.system()}")
    print(f"Machine:      {platform.machine()}")
    print(f"Python:       {platform.python_version()}")
    print(f"Executable:   {sys.executable}")

    failed = False

    if platform.machine() != EXPECTED_MACHINE:
        print(f"ERROR: Expected {EXPECTED_MACHINE}.")
        failed = True

    if sys.version_info[:2] != EXPECTED_PYTHON:
        print(f"ERROR: Expected Python {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}.")
        failed = True

    print("\n=== Installed metadata ===")
    for name in (
        "numpy",
        "pillow",
        "opencv-python-headless",
        "torch",
        "torchvision",
        "ultralytics",
    ):
        print(f"{name:24} {package_version(name)}")

    print("\n=== Native imports ===")
    try:
        import numpy as np
        print(f"NumPy OK:      {np.__version__}")
    except Exception as exc:
        print(f"NumPy FAILED:  {exc!r}")
        failed = True

    try:
        import cv2
        print(f"OpenCV OK:     {cv2.__version__}")
        build = cv2.getBuildInformation()
        ffmpeg_line = next(
            (line.strip() for line in build.splitlines() if "FFMPEG:" in line),
            "FFMPEG status unavailable",
        )
        print(f"OpenCV backend: {ffmpeg_line}")
    except Exception as exc:
        print(f"OpenCV FAILED: {exc!r}")
        failed = True

    # Run Torch in a child process so SIGILL can be reported clearly instead
    # of terminating this verification program.
    torch_test = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch; "
                "print('Torch OK:', torch.__version__); "
                "print(torch.rand(2, 2))"
            ),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    if torch_test.stdout:
        print(torch_test.stdout.rstrip())
    if torch_test.returncode != 0:
        print(f"Torch FAILED with exit code {torch_test.returncode}.")
        if torch_test.returncode in (-4, 132):
            print("This indicates SIGILL / an unsupported CPU instruction.")
        if torch_test.stderr:
            print(torch_test.stderr.rstrip())
        failed = True

    if not failed:
        try:
            from ultralytics import YOLO  # noqa: F401
            print("Ultralytics OK")
        except Exception as exc:
            print(f"Ultralytics FAILED: {exc!r}")
            failed = True

    print("\n=== Result ===")
    if failed:
        print("Environment verification FAILED.")
        return 1

    print("Environment verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
