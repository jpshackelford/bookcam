"""Turn OCR text lines with positions into pages and paragraphs. Pure logic, no OS dependencies."""

import re
import statistics
from dataclasses import dataclass

import numpy as np

from .base import OcrResult, PageText


@dataclass(frozen=True)
class Line:
    text: str
    confidence: float
    x0: float  # all coordinates normalized 0..1, origin top-left
    y0: float
    x1: float
    y1: float


GUTTER_BINS = 400
MIN_GUTTER_WIDTH = 0.02
MIN_LINES_PER_PAGE = 3
EDGE_MARGIN = 0.004
LOW_CONFIDENCE = 0.5
MAX_LOW_CONFIDENCE_SHARE = 0.10


def find_gutter(lines: list[Line]) -> float | None:
    """x position of the widest empty vertical band near the middle, if the text clearly forms two pages."""
    coverage = np.zeros(GUTTER_BINS, dtype=bool)
    for ln in lines:
        coverage[int(ln.x0 * GUTTER_BINS) : int(np.ceil(ln.x1 * GUTTER_BINS)) + 1] = True
    lo, hi = int(0.3 * GUTTER_BINS), int(0.7 * GUTTER_BINS)
    best_start, best_len, run_start = None, 0, None
    for i in range(lo, hi + 1):
        empty = i < hi and not coverage[i]
        if empty and run_start is None:
            run_start = i
        elif not empty and run_start is not None:
            if i - run_start > best_len:
                best_start, best_len = run_start, i - run_start
            run_start = None
    if best_start is None or best_len / GUTTER_BINS < MIN_GUTTER_WIDTH:
        return None
    gutter = (best_start + best_len / 2) / GUTTER_BINS
    left = sum(1 for ln in lines if (ln.x0 + ln.x1) / 2 < gutter)
    if min(left, len(lines) - left) < MIN_LINES_PER_PAGE:
        return None
    return gutter


def _join(previous: str, nxt: str) -> str:
    if re.search(r"[A-Za-z]-$", previous) and nxt[:1].islower():
        return previous[:-1] + nxt
    return previous + " " + nxt


def build_page(lines: list[Line], position: str) -> PageText:
    ordered = sorted(lines, key=lambda ln: (ln.y0 + ln.y1) / 2)
    height = statistics.median(ln.y1 - ln.y0 for ln in ordered)
    margin = float(np.percentile([ln.x0 for ln in ordered], 10))
    paragraphs: list[str] = []
    prev: Line | None = None
    for ln in ordered:
        new_paragraph = prev is None or (ln.y0 - prev.y1) > 0.6 * height or (ln.x0 - margin) > 1.0 * height
        if new_paragraph:
            paragraphs.append(ln.text)
        else:
            paragraphs[-1] = _join(paragraphs[-1], ln.text)
        prev = ln
    label = next((t for t in (ordered[0].text.strip(), ordered[-1].text.strip()) if re.fullmatch(r"\d{1,4}", t)), None)
    return PageText(position=position, label=label, text="\n\n".join(paragraphs))


def layout_result(lines: list[Line]) -> OcrResult:
    if not lines:
        return OcrResult(pages=[PageText("single", None, "")], legible=True, issues=["no text found"])
    gutter = find_gutter(lines)
    if gutter is None:
        pages = [build_page(lines, "single")]
    else:
        left = [ln for ln in lines if (ln.x0 + ln.x1) / 2 < gutter]
        right = [ln for ln in lines if (ln.x0 + ln.x1) / 2 >= gutter]
        pages = [build_page(left, "left"), build_page(right, "right")]

    issues = []
    total_chars = sum(len(ln.text) for ln in lines)
    low_chars = sum(len(ln.text) for ln in lines if ln.confidence < LOW_CONFIDENCE)
    if low_chars / total_chars > MAX_LOW_CONFIDENCE_SHARE:
        issues.append(f"{100 * low_chars / total_chars:.0f}% of characters have low OCR confidence")
    if any(ln.x0 < EDGE_MARGIN or ln.y0 < EDGE_MARGIN or ln.x1 > 1 - EDGE_MARGIN or ln.y1 > 1 - EDGE_MARGIN
           for ln in lines):
        issues.append("text touches the image edge (possibly cut off)")
    return OcrResult(pages=pages, legible=not issues, issues=issues)
