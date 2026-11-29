"""Cheap per-frame measurements: how much the scene moved, and how sharp the text is."""

from dataclasses import dataclass

import cv2
import numpy as np

Roi = tuple[float, float, float, float]  # x, y, w, h as fractions of the frame


@dataclass(frozen=True)
class Analysis:
    small: np.ndarray  # blurred low-res grayscale, for motion comparison
    sharpness: float
    ink: float  # how much darker the strongest strokes are than their surroundings (gray levels)
    paper: float = 1.0  # fraction of center frame that looks like bright low-chroma paper


def crop_roi(image: np.ndarray, roi: Roi | None) -> np.ndarray:
    if roi is None:
        return image
    h, w = image.shape[:2]
    x, y, rw, rh = roi
    x0, y0 = int(x * w), int(y * h)
    return image[y0 : y0 + int(rh * h), x0 : x0 + int(rw * w)]


def _resize_to_width(gray: np.ndarray, width: int) -> np.ndarray:
    h, w = gray.shape
    if w <= width:
        return gray
    return cv2.resize(gray, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def focus_measure(gray: np.ndarray) -> float:
    """Mean squared gradient over the strongest 0.5% of pixels.

    Using the top 0.5% keeps sparse pages (preface, title, chapter openers) comparable
    to dense body spreads while preserving >2x separation between focused and blurry frames.
    """
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    sample = (gx * gx + gy * gy)[::2, ::2].ravel()  # subsampling keeps this fast at 8MP
    k = max(1, sample.size // 200)
    return float(np.partition(sample, sample.size - k)[-k:].mean())


def ink_contrast(gray: np.ndarray) -> float:
    """99th percentile of (local background - pixel).

    Blank paper scores near the sensor noise. Even badly blurred text keeps a clear
    score, which is how a blank page is told apart from an out-of-focus one.
    Smooth shading, such as a gutter shadow, is part of the local background and cancels out.
    """
    darker = cv2.subtract(cv2.blur(gray, (31, 31)), gray)  # saturating: max(0, background - pixel)
    cumulative = np.cumsum(np.bincount(darker.ravel(), minlength=256))
    return float(np.searchsorted(cumulative, 0.99 * darker.size))


def paper_fraction(bgr: np.ndarray, width: int = 320) -> float:
    """Fraction of the center 70% of the frame that looks like paper (bright, low chroma in CIELAB).

    Rejects empty wooden/dark desks and closed colored covers while still passing real blank pages.
    """
    h, w = bgr.shape[:2]
    small = bgr if w <= width else cv2.resize(bgr, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    center = small[int(0.15 * sh) : max(1, int(0.85 * sh)), int(0.15 * sw) : max(1, int(0.85 * sw))]
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0] * (100.0 / 255.0)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    return float(((lightness > 55.0) & (chroma < 22.0)).mean())


class FrameAnalyzer:
    def __init__(self, roi: Roi | None = None, motion_width: int = 320, focus_width: int = 1280):
        self.roi = roi
        self.motion_width = motion_width
        self.focus_width = focus_width

    def analyze(self, frame_bgr: np.ndarray) -> Analysis:
        cropped = crop_roi(frame_bgr, self.roi)
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        focus_gray = _resize_to_width(gray, self.focus_width)
        small = cv2.GaussianBlur(_resize_to_width(focus_gray, self.motion_width), (5, 5), 0)
        return Analysis(
            small=small,
            sharpness=focus_measure(focus_gray),
            ink=ink_contrast(focus_gray),
            paper=paper_fraction(cropped, self.motion_width),
        )


def change_fraction(a: np.ndarray, b: np.ndarray, threshold: float = 14.0) -> float:
    """Fraction of pixels that differ noticeably, ignoring uniform brightness shifts.

    Removing the mean means a camera auto-exposure adjustment does not look like motion.
    """
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    diff = np.abs((af - af.mean()) - (bf - bf.mean()))
    return float((diff > threshold).mean())


def rotate_cw(image: np.ndarray, cw_steps: int) -> np.ndarray:
    """Rotate an image by cw_steps * 90 degrees clockwise."""
    steps = cw_steps % 4
    if steps == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if steps == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    if steps == 3:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image
