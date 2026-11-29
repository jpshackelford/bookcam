"""Real-time local hand detection via Apple Vision (VNDetectHumanHandPoseRequest)."""

from __future__ import annotations

from dataclasses import dataclass
import sys

import cv2
import numpy as np


@dataclass(frozen=True)
class HandBox:
    x0: float
    y0: float
    x1: float
    y1: float
    joints: int
    max_confidence: float


def rotate_box_cw(box: tuple[float, float, float, float], cw_steps: int) -> tuple[float, float, float, float]:
    """Rotate a normalized (x0, y0, x1, y1) top-left box clockwise by cw_steps * 90 degrees."""
    x0, y0, x1, y1 = box
    steps = cw_steps % 4
    if steps == 0:
        return (x0, y0, x1, y1)
    if steps == 1:
        return (1.0 - y1, x0, 1.0 - y0, x1)
    if steps == 2:
        return (1.0 - x1, 1.0 - y1, 1.0 - x0, 1.0 - y0)
    return (y0, 1.0 - x1, y1, 1.0 - x0)


class AppleHandDetector:
    """Fast local hand detector (~14ms/frame on Apple Silicon Neural Engine).

    Uses Vision's built-in VNDetectHumanHandPoseRequest — zero external model downloads.
    """

    def __init__(
        self,
        max_side: int = 640,
        min_joints: int = 5,
        joint_confidence: float = 0.40,
        min_max_confidence: float = 0.55,
    ):
        self.max_side = max_side
        self.min_joints = min_joints
        self.joint_confidence = joint_confidence
        self.min_max_confidence = min_max_confidence
        self._available = False
        if sys.platform == "darwin":
            try:
                import Foundation  # noqa: F401
                import Vision  # noqa: F401

                self._available = True
            except ImportError:
                self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def warm_up(self) -> None:
        if not self._available:
            return
        try:
            self.detect(np.full((120, 160, 3), 240, np.uint8))
        except Exception:
            pass

    def detect(self, bgr: np.ndarray) -> list[HandBox]:
        if not self._available:
            return []
        import Vision
        from Foundation import NSData

        h, w = bgr.shape[:2]
        scale = self.max_side / max(h, w, 1)
        if scale < 1.0:
            small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return []
        data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
        req = Vision.VNDetectHumanHandPoseRequest.alloc().init()
        req.setMaximumHandCount_(2)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        ok_req, _ = handler.performRequests_error_([req], None)
        if not ok_req:
            return []

        boxes: list[HandBox] = []
        for obs in list(req.results() or []):
            pts, _ = obs.recognizedPointsForGroupKey_error_(Vision.VNRecognizedPointGroupKeyAll, None)
            good = [
                (float(p.location().x), 1.0 - float(p.location().y), float(p.confidence()))
                for p in (pts or {}).values()
                if float(p.confidence()) >= self.joint_confidence
            ]
            if len(good) < self.min_joints:
                continue
            max_c = max(g[2] for g in good)
            if max_c < self.min_max_confidence:
                continue
            xs = [g[0] for g in good]
            ys = [g[1] for g in good]
            boxes.append(HandBox(
                x0=max(0.0, min(xs) - 0.02),
                y0=max(0.0, min(ys) - 0.02),
                x1=min(1.0, max(xs) + 0.02),
                y1=min(1.0, max(ys) + 0.02),
                joints=len(good),
                max_confidence=max_c,
            ))
        return boxes
