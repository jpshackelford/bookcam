"""Visual cues: big status banner, OCR background-queue progress bar, and operator prompts."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import Phase

GREEN, AMBER, BLUE, RED, TEAL = (60, 200, 60), (0, 170, 255), (190, 120, 40), (50, 50, 220), (160, 140, 30)
DISPLAY_WIDTH = 1100
BANNER_H = 120
FOOTER_H = 92
FLASH_S = 0.2
FLAG_SHOW_S = 8.0


@dataclass
class Status:
    phase: Phase = Phase.MOVING
    captures: int = 0
    pending: int = 0
    ocr_done: int = 0
    ocr_queued: int = 0
    flagged: int = 0
    last_capture_t: float = -1e9
    flag_text: str = ""
    flag_t: float = -1e9
    stage_title: str = ""
    stage_subtitle: str = ""
    debug: dict[str, float] = field(default_factory=dict)


def _banner(status: Status, now: float) -> tuple[str, str, tuple[int, int, int]]:
    if status.stage_title:
        if now - status.last_capture_t < 0.8:
            return "SAVED — NEXT", status.stage_title, GREEN
        if status.phase is Phase.SETTLING:
            return "HOLD STILL", status.stage_title, AMBER
        return status.stage_title, status.stage_subtitle, TEAL
    if status.phase is Phase.WAIT_TURN:
        return "TURN PAGE", f"page {status.captures} saved", GREEN
    if status.phase is Phase.SETTLING:
        return "HOLD STILL", "waiting for focus", AMBER
    if status.captures == 0:
        return "PLACE BOOK", "hold the page still", AMBER
    return "...", "turning", BLUE


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float, color=(255, 255, 255), thickness=2) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_queue_bar(canvas: np.ndarray, status: Status, y_top: int, bar_h: int) -> None:
    """Draw OCR processed vs queued counts and a visual segmented progress bar."""
    w = canvas.shape[1]
    queued = max(status.ocr_queued, status.captures)
    done = min(status.ocr_done, queued)
    pending = max(0, status.pending)

    if queued == 0:
        summary = "OCR queue: idle (0 pages)"
    elif pending == 0:
        summary = f"OCR: {done}/{queued} done  (queue clear)"
    else:
        summary = f"OCR: {done}/{queued} done  |  {pending} queued"
    if status.flagged:
        summary += f"  |  {status.flagged} flagged"

    _text(canvas, summary, (16, y_top + int(bar_h * 0.68)), 0.72)

    # Progress bar on the right side of the footer
    bar_x0 = int(w * 0.62)
    bar_x1 = w - 20
    bar_y0 = y_top + 10
    bar_y1 = y_top + bar_h - 10
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (75, 75, 75), -1)

    if queued > 0:
        inner_w = max(1, bar_x1 - bar_x0 - 4)
        done_w = int(round(inner_w * (done / queued)))
        if done_w > 0:
            cv2.rectangle(canvas, (bar_x0 + 2, bar_y0 + 2), (bar_x0 + 2 + done_w, bar_y1 - 2), GREEN, -1)
        if pending > 0:
            pend_w = max(4, inner_w - done_w)
            cv2.rectangle(
                canvas,
                (bar_x0 + 2 + done_w, bar_y0 + 2),
                (min(bar_x1 - 2, bar_x0 + 2 + done_w + pend_w), bar_y1 - 2),
                AMBER,
                -1,
            )
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (180, 180, 180), 2)


def render(frame: np.ndarray, status: Status, now: float) -> np.ndarray:
    h, w = frame.shape[:2]
    view = cv2.resize(frame, (DISPLAY_WIDTH, round(h * DISPLAY_WIDTH / w)), interpolation=cv2.INTER_AREA)
    title, subtitle, color = _banner(status, now)

    if now - status.last_capture_t < FLASH_S:
        view = cv2.addWeighted(view, 0.5, np.full_like(view, 255), 0.5, 0)
    cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), color, 14)

    canvas = np.zeros((BANNER_H + view.shape[0] + FOOTER_H, view.shape[1], 3), np.uint8)
    canvas[:BANNER_H] = color
    canvas[BANNER_H : BANNER_H + view.shape[0]] = view
    title_scale = 2.0 if len(title) > 12 else 2.6
    _text(canvas, title, (24, 78), title_scale, thickness=4 if title_scale < 2.5 else 5)
    sub_x = max(460, view.shape[1] - min(520, max(330, len(subtitle) * 14)))
    _text(canvas, subtitle, (sub_x, 74), 0.8)

    footer_y = BANNER_H + view.shape[0]
    flagged_recently = bool(status.flag_text and now - status.flag_t < FLAG_SHOW_S)
    if flagged_recently:
        alert_h = 42
        canvas[footer_y : footer_y + alert_h] = RED
        _text(canvas, status.flag_text[:78], (16, footer_y + 30), 0.72)
        canvas[footer_y + alert_h :] = (35, 35, 35)
        _draw_queue_bar(canvas, status, footer_y + alert_h, FOOTER_H - alert_h)
    else:
        canvas[footer_y:] = (35, 35, 35)
        _draw_queue_bar(canvas, status, footer_y + 18, FOOTER_H - 36)

    if status.debug:
        info = "  ".join(f"{k}={v:.3g}" for k, v in status.debug.items())
        _text(canvas, info, (16, BANNER_H + 30), 0.6)
    return canvas


class Window:
    NAME = "pageturn  (r: rotate, Space: next/skip, Esc: quit)"

    def __init__(self) -> None:
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        self.last_key = -1

    def show(self, image: np.ndarray) -> bool:
        """Draw the image; return False when the operator asks to quit."""
        cv2.imshow(self.NAME, image)
        key = cv2.waitKey(1) & 0xFF
        self.last_key = key
        return key not in (27, ord("q"))

    def close(self) -> None:
        cv2.destroyAllWindows()
