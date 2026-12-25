import contextlib
import os
import subprocess
import sys

import cv2
import numpy as np

from ..constants import PLATFORM
from .Colors import Colors


@contextlib.contextmanager
def suppress_stdout_stderr():
    """Suppress stdout and stderr by redirecting them to /dev/null."""
    with open(os.devnull, "w") as devnull:
        old_stdout_fd = os.dup(1)
        old_stderr_fd = os.dup(2)
        try:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
        finally:
            os.dup2(old_stdout_fd, 1)
            os.dup2(old_stderr_fd, 2)
            os.close(old_stdout_fd)
            os.close(old_stderr_fd)


def log(message: str):
    print("BACKEND: " + message, file=sys.stderr)


def warnAndLog(message: str):
    print("WARNING: " + message, file=sys.stderr)


def log_error(message: str):
    print(Colors.RED + "ERROR: " + message + Colors.RESET, file=sys.stderr)


def resize_image_np(image: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Resize an (H, W, C) image."""
    height, width = image.shape[:2]
    if (target_width, target_height) == (width, height):
        return image
    downscaling = target_width < width or target_height < height
    interpolation = cv2.INTER_AREA if downscaling else cv2.INTER_LANCZOS4
    return cv2.resize(image, (target_width, target_height), interpolation=interpolation)


def resize_image_bytes(image_bytes, width: int, height: int, target_width: int, target_height: int):
    """Resize raw RGB24/RGB48 pixels held in any contiguous buffer."""
    if (target_width, target_height) == (width, height):
        return image_bytes
    # Inspect the buffer without copying a full UHD frame merely to determine the pixel depth.
    channels = memoryview(image_bytes).nbytes / (height * width)
    dtype = np.uint8 if channels == 3 else np.uint16
    image = np.frombuffer(image_bytes, dtype=dtype).reshape(height, width, 3)
    return resize_image_np(image, target_width, target_height).tobytes()


class subprocess_popen_without_terminal(subprocess.Popen):
    """Start a process without a terminal window, isolated from the console's Ctrl+C."""

    def __init__(self, *args, **kwargs):
        if PLATFORM == "win32":
            kwargs["startupinfo"] = subprocess.STARTUPINFO()
            kwargs["startupinfo"].dwFlags |= subprocess.STARTF_USESHOWWINDOW
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        super().__init__(*args, **kwargs)


def has_system_cuda() -> bool:
    """Whether CuPy can use a system CUDA installation."""
    try:
        import cupy

        return cupy.cuda.get_cuda_path() is not None
    except Exception:
        return False
