"""Turn OCR text lines with positions into pages and paragraphs. Pure logic, no OS dependencies."""

import re
import statistics
import numpy as np

from .base import Line, OcrResult, PageText


MIN_GUTTER_WIDTH = 0.008
GUTTER_SLOPE_STEPS = 20  # searches slopes in [-0.30, +0.30] (~ +/-16.7 deg tilt)
GUTTER_SLOPE_STEP = 0.015
MIN_LINES_PER_PAGE = 3
EDGE_MARGIN = 0.004
LOW_CONFIDENCE = 0.5
MAX_LOW_CONFIDENCE_SHARE = 0.10


def find_gutter_line(lines: list[Line]) -> tuple[float, float] | None:
    """Return (gutter_x_at_mid_y, slope) for x(y) = gutter + slope * (y - 0.5), or None for a single page."""
    if len(lines) < 2 * MIN_LINES_PER_PAGE:
        return None
    best: tuple[float, float, float] | None = None  # (score, gutter, slope)
    for k in range(-GUTTER_SLOPE_STEPS, GUTTER_SLOPE_STEPS + 1):
        slope = k * GUTTER_SLOPE_STEP
        projected = []
        for ln in lines:
            shift = slope * (0.5 * (ln.y0 + ln.y1) - 0.5)
            projected.append((ln.x0 - shift, ln.x1 - shift))
        all_x0 = min(s for s, _ in projected)
        all_x1 = max(e for _, e in projected)
        span = all_x1 - all_x0
        if span <= 0:
            continue
        search_lo = max(0.0, all_x0 + 0.30 * span)
        search_hi = min(1.0, all_x0 + 0.70 * span)

        merged: list[tuple[float, float]] = []
        for s, e in sorted(projected):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        for i in range(len(merged) - 1):
            gap_lo = max(merged[i][1], search_lo)
            gap_hi = min(merged[i + 1][0], search_hi)
            width = gap_hi - gap_lo
            if width < MIN_GUTTER_WIDTH:
                continue
            gutter = 0.5 * (merged[i][1] + merged[i + 1][0])
            if not (search_lo <= gutter <= search_hi):
                continue
            left = sum(1 for s, e in projected if 0.5 * (s + e) < gutter)
            if min(left, len(projected) - left) < MIN_LINES_PER_PAGE:
                continue
            score = width - 0.005 * abs(slope)
            if best is None or score > best[0]:
                best = (score, gutter, slope)
    return None if best is None else (best[1], best[2])


def find_gutter(lines: list[Line]) -> float | None:
    """x position (at mid-height) of the widest empty gutter band near the middle, or None."""
    found = find_gutter_line(lines)
    return None if found is None else found[0]


def _join(previous: str, nxt: str) -> str:
    if re.search(r"[A-Za-z]-$", previous) and nxt[:1].islower():
        return previous[:-1] + nxt
    return previous + " " + nxt


def _extract_label(ordered: list[Line], y_adj: list[float], step: float) -> str | None:
    """Find a digit-only printed page number in the top or bottom header/footer band."""
    top_y, bot_y = y_adj[0], y_adj[-1]
    band_indices: list[int] = []
    for i in range(len(ordered)):
        if i < 2 or (y_adj[i] - top_y) <= 1.5 * step:
            band_indices.append(i)
    for i in range(len(ordered) - 1, -1, -1):
        if i >= len(ordered) - 2 or (bot_y - y_adj[i]) <= 1.5 * step:
            if i not in band_indices:
                band_indices.append(i)
    for i in band_indices:
        t = ordered[i].text.strip()
        if re.fullmatch(r"\d{1,4}", t):
            return t
    return None


def build_page(lines: list[Line], position: str, slope: float = 0.0) -> PageText:
    def _y_adj(ln: Line) -> float:
        return 0.5 * (ln.y0 + ln.y1) + slope * (0.5 * (ln.x0 + ln.x1) - 0.5)

    def _x_adj(ln: Line) -> float:
        return ln.x0 - slope * (0.5 * (ln.y0 + ln.y1) - 0.5)

    ordered = sorted(lines, key=_y_adj)
    y_adj = [_y_adj(ln) for ln in ordered]
    x_adj = [_x_adj(ln) for ln in ordered]

    height = statistics.median(ln.y1 - ln.y0 for ln in ordered)
    dys = [y_adj[i] - y_adj[i - 1] for i in range(1, len(ordered)) if (y_adj[i] - y_adj[i - 1]) > 0.005]
    pitch = statistics.median(dys) if len(dys) >= 3 else height
    step = min(height, pitch)
    margin = float(np.percentile(x_adj, 10))

    paragraphs: list[str] = []
    for i, ln in enumerate(ordered):
        if i == 0:
            new_paragraph = True
        else:
            gap = (y_adj[i] - y_adj[i - 1]) - step
            indented = (x_adj[i] - margin) > 1.0 * step and (x_adj[i] - x_adj[i - 1]) > 0.5 * step
            new_paragraph = gap > 0.5 * step or indented
        if new_paragraph:
            paragraphs.append(ln.text)
        else:
            paragraphs[-1] = _join(paragraphs[-1], ln.text)
    label = _extract_label(ordered, y_adj, step)
    return PageText(position=position, label=label, text="\n\n".join(paragraphs))


def layout_result(lines: list[Line]) -> OcrResult:
    if not lines:
        return OcrResult(pages=[PageText("single", None, "")], legible=True, issues=["no text found"], lines=[])
    found = find_gutter_line(lines)
    if found is None:
        pages = [build_page(lines, "single")]
    else:
        gutter, slope = found
        left = [ln for ln in lines if 0.5 * (ln.x0 + ln.x1) - slope * (0.5 * (ln.y0 + ln.y1) - 0.5) < gutter]
        right = [ln for ln in lines if 0.5 * (ln.x0 + ln.x1) - slope * (0.5 * (ln.y0 + ln.y1) - 0.5) >= gutter]
        pages = [build_page(left, "left", slope), build_page(right, "right", slope)]

    issues = []
    total_chars = sum(len(ln.text) for ln in lines)
    low_chars = sum(len(ln.text) for ln in lines if ln.confidence < LOW_CONFIDENCE)
    if total_chars > 0 and low_chars / total_chars > MAX_LOW_CONFIDENCE_SHARE:
        issues.append(f"{100 * low_chars / total_chars:.0f}% of characters have low OCR confidence")
    if any(ln.x0 < EDGE_MARGIN or ln.y0 < EDGE_MARGIN or ln.x1 > 1 - EDGE_MARGIN or ln.y1 > 1 - EDGE_MARGIN
           for ln in lines):
        issues.append("text touches the image edge (possibly cut off)")
    return OcrResult(pages=pages, legible=not issues, issues=issues, lines=list(lines))
