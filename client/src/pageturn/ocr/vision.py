"""Local OCR with Apple's Vision framework (macOS only; runs on the Neural Engine/GPU)."""

import math
import statistics
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

from .base import Line, OcrResult
from .layout import layout_result

# CGImagePropertyOrientation values for applying k * 90 deg clockwise rotation to make an image upright.
_ORIENT_BY_CW_STEPS = (1, 6, 3, 8)


def _median_text_angle_deg(observations) -> float:
    """Median baseline angle of recognized lines in degrees (image coords: +90 = rotated 90 deg CW)."""
    angles: list[float] = []
    fallback: list[float] = []
    for obs in observations:
        tl, tr = obs.topLeft(), obs.topRight()
        angle = math.degrees(math.atan2(tl.y - tr.y, tr.x - tl.x))
        fallback.append(angle)
        text = str(obs.topCandidates_(1)[0].string())
        if len(text.strip()) >= 4:
            angles.append(angle)
    sample = angles or fallback
    return statistics.median(sample) if sample else 0.0


class AppleVisionOcr:
    def __init__(
        self,
        languages: tuple[str, ...] = ("en-US",),
        min_text_height: float = 0.005,
        cache_orientation: bool = True,
    ):
        if sys.platform != "darwin":
            raise RuntimeError("The Apple Vision backend only runs on macOS")
        try:
            import Vision  # noqa: F401  (pyobjc-framework-Vision)
        except ImportError as e:
            raise RuntimeError("Install the macOS extras: uv sync --extra macos") from e
        self.name = "apple-vision"
        self.languages = list(languages)
        self.min_text_height = min_text_height
        self.cache_orientation = cache_orientation
        self._lock = threading.Lock()
        self._cw_steps = 0

    def _make_request(self, language_correction: bool = True):
        import Vision

        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(language_correction)
        request.setRecognitionLanguages_(self.languages)
        request.setMinimumTextHeight_(self.min_text_height)
        return request

    def warm_up(self) -> None:
        """Run a tiny throwaway recognition so Vision loads its models before the first real page."""
        import Vision
        from Foundation import NSData

        img = np.full((64, 160, 3), 240, np.uint8)
        cv2.putText(img, "ready", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return
        raw = buf.tobytes()
        data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        handler.performRequests_error_([self._make_request()], None)

    def detect_orientation(self, frame_bgr: np.ndarray, width: int = 960) -> int | None:
        """Return 90-deg CW steps (0..3) needed to make frame_bgr upright, or None if too little text."""
        import Vision
        from Foundation import NSData

        h, w = frame_bgr.shape[:2]
        small = frame_bgr if w <= width else cv2.resize(
            frame_bgr, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA
        )
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        raw = buf.tobytes()
        data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        request = self._make_request(language_correction=False)
        ok, _ = handler.performRequests_error_([request], None)
        if not ok:
            return None
        angles = []
        for obs in request.results() or []:
            if len(str(obs.topCandidates_(1)[0].string()).strip()) < 4:
                continue
            tl, tr = obs.topLeft(), obs.topRight()
            angles.append(math.degrees(math.atan2(tl.y - tr.y, tr.x - tl.x)))
        if len(angles) < 3:
            return None
        return (-round(statistics.median(angles) / 90.0)) % 4

    def _recognize_url(self, url, orientation: int):
        import Vision

        handler = Vision.VNImageRequestHandler.alloc().initWithURL_orientation_options_(url, orientation, None)
        request = self._make_request()
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision text recognition failed: {error}")
        return request.results() or []

    def read(self, image_path: Path) -> OcrResult:
        from Foundation import NSURL

        url = NSURL.fileURLWithPath_(str(image_path))
        if self.cache_orientation:
            with self._lock:
                cw_steps = self._cw_steps
        else:
            cw_steps = 0
        observations = self._recognize_url(url, _ORIENT_BY_CW_STEPS[cw_steps])
        if observations:
            delta_cw = (-round(_median_text_angle_deg(observations) / 90.0)) % 4
            if delta_cw != 0:
                cw_steps = (cw_steps + delta_cw) % 4
                if self.cache_orientation:
                    with self._lock:
                        self._cw_steps = cw_steps
                observations = self._recognize_url(url, _ORIENT_BY_CW_STEPS[cw_steps])

        lines = []
        for obs in observations:
            candidate = obs.topCandidates_(1)[0]
            box = obs.boundingBox()  # normalized, origin bottom-left
            x0, y0 = box.origin.x, box.origin.y
            lines.append(Line(
                text=str(candidate.string()),
                confidence=float(candidate.confidence()),
                x0=x0, x1=x0 + box.size.width,
                y0=1 - (y0 + box.size.height), y1=1 - y0,
            ))
        result = layout_result(lines)
        result.rotation_cw = cw_steps
        return result
