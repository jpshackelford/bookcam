"""Synthetic overhead-camera footage of a book being read, with known ground truth."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 960, 30
WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have an "
         "had they you were their one all we can her has there been if more when will would who so no").split()


@dataclass
class PageSpec:
    seed: int
    blank: bool = False
    focus_s: float = 0.5  # autofocus settle time after the turn
    blur_forever: float = 0.0  # >0: focus never resolves (sigma stays this large)
    hold_s: float = 1.5  # how long the page stays still
    hand_wave_s: float = 0.0  # a hand passes over the still page without turning it


@dataclass
class Truth:
    page: int
    turn_end_t: float
    focus_done_t: float
    still_end_t: float


def render_spread(seed: int, left_label: int, blank: bool) -> np.ndarray:
    img = Image.new("RGB", (W, H), (236, 233, 222))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    rng = np.random.default_rng(seed)
    draw.rectangle([W // 2 - 10, 0, W // 2 + 10, H], fill=(205, 202, 192))
    for side, x0, label in ((0, 90, left_label), (1, 700, left_label + 1)):
        if not blank:
            for row in range(26):
                n = int(rng.integers(6, 9))
                line = " ".join(rng.choice(WORDS, n))
                draw.text((x0, 90 + row * 29), line, fill=(25, 25, 25), font=font)
        draw.text((x0 + 220, H - 70), str(label), fill=(25, 25, 25), font=font)
    return np.asarray(img)[:, :, ::-1].copy()  # BGR


def _noisy(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)


def _hand(img: np.ndarray, x: int, y: int = 330) -> None:
    cv2.rectangle(img, (max(0, x - 80), y), (min(W, x + 80), y + 300), (110, 140, 200), -1)


def build_footage(specs: list[PageSpec], lead_in_s: float = 0.0) -> tuple[list[np.ndarray], list[Truth]]:
    rng = np.random.default_rng(0)
    frames: list[np.ndarray] = []
    truth: list[Truth] = []
    previous = np.full((H, W, 3), (120, 125, 130), np.uint8)  # empty desk before the first page

    for i, spec in enumerate(specs):
        page = render_spread(spec.seed, 2 * i, spec.blank)
        turn_frames = 15
        for k in range(1, turn_frames + 1):
            edge = int(k / turn_frames * W)
            out = previous.copy()
            out[:, :edge] = page[:, :edge]
            _hand(out, edge)
            frames.append(_noisy(out, rng))
        turn_end_t = len(frames) / FPS

        focus_frames = max(1, int(spec.focus_s * FPS))
        for k in range(focus_frames):
            sigma = spec.blur_forever or 6.0 * (1 - (k + 1) / focus_frames) ** 2
            blurred = cv2.GaussianBlur(page, (0, 0), sigma) if sigma > 0.05 else page
            frames.append(_noisy(blurred, rng))
        focus_done_t = len(frames) / FPS

        sharp = cv2.GaussianBlur(page, (0, 0), spec.blur_forever) if spec.blur_forever else page
        hold_frames = int(spec.hold_s * FPS)
        wave_frames = int(spec.hand_wave_s * FPS)
        for k in range(hold_frames):
            out = sharp.copy()
            if k < wave_frames:
                _hand(out, int(k / max(1, wave_frames) * W), y=120)
            frames.append(_noisy(out, rng))
        truth.append(Truth(i, turn_end_t, focus_done_t, len(frames) / FPS))
        previous = sharp
    return frames, truth


def write_video(path: str, frames: list[np.ndarray]) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        writer.write(f)
    writer.release()
