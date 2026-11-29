"""Frame sources: a live camera (always the newest frame) or a video file (for testing/tuning)."""

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    t: float  # seconds
    index: int


class CameraSource:
    """Reads on a background thread and always hands out the newest frame.

    If analysis is slower than the camera, older frames are dropped so cue
    latency never grows.
    """

    def __init__(self, index: int, width: int, height: int, fps: int):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}. Run `pageturn cameras` to list them.")
        # MJPG is needed for high resolution at a usable frame rate over USB.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._error: str | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        start = time.monotonic()
        index = 0
        while not self._stop:
            ok, image = self.cap.read()
            if not ok:
                with self._cond:
                    self._error = "Camera stopped delivering frames (unplugged?)"
                    self._cond.notify_all()
                return
            frame = Frame(image, time.monotonic() - start, index)
            index += 1
            with self._cond:
                self._latest = frame
                self._cond.notify_all()

    def frames(self) -> Iterator[Frame]:
        last = -1
        while True:
            with self._cond:
                while not self._error and (self._latest is None or self._latest.index == last):
                    self._cond.wait(timeout=1.0)
                if self._error:
                    raise RuntimeError(self._error)
                frame = self._latest
            assert frame is not None
            last = frame.index
            yield frame

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=2)
        self.cap.release()


class FileSource:
    """Plays a video file. Timestamps come from the file so results do not depend on speed."""

    def __init__(self, path: str, realtime: bool):
        if not Path(path).exists():
            raise FileNotFoundError(path)
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.realtime = realtime

    def frames(self) -> Iterator[Frame]:
        start = time.monotonic()
        index = 0
        while True:
            ok, image = self.cap.read()
            if not ok:
                return
            t = index / self.fps
            if self.realtime:
                delay = start + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield Frame(image, t, index)
            index += 1

    def close(self) -> None:
        self.cap.release()


def open_source(spec: str, width: int, height: int, fps: int, realtime: bool):
    if spec.isdigit():
        return CameraSource(int(spec), width, height, fps)
    return FileSource(spec, realtime)


def list_cameras(max_index: int = 8) -> list[str]:
    macos_names = _macos_camera_names()
    limit = len(macos_names) if macos_names else max_index
    lines = []
    for i in range(limit):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            name = _device_name(i, macos_names)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            lines.append(f"{i}: {name or 'camera'} ({w}x{h} default)")
        cap.release()
    return lines


def _macos_camera_names() -> list[str]:
    import sys

    if sys.platform != "darwin":
        return []
    try:
        import objc

        ns: dict = {}
        objc.loadBundle("AVFoundation", ns, bundle_path="/System/Library/Frameworks/AVFoundation.framework")
        devices = sorted(
            ns["AVCaptureDevice"].devicesWithMediaType_("vide"),
            key=lambda d: str(d.uniqueID()),
        )
        return [str(d.localizedName()) for d in devices]
    except Exception:
        return []


def _device_name(index: int, macos_names: list[str] | None = None) -> str | None:
    if macos_names is not None and 0 <= index < len(macos_names):
        return macos_names[index]
    path = Path(f"/sys/class/video4linux/video{index}/name")
    return path.read_text().strip() if path.exists() else None
