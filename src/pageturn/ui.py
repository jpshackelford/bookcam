"""Visual cues: fullscreen widescreen preview, black right-hand sidebar, and OCR queue progress."""

from dataclasses import dataclass, field
import sys
import textwrap

import cv2
import numpy as np

from .detector import Phase

GREEN, AMBER, BLUE, RED, TEAL = (60, 200, 60), (0, 170, 255), (190, 120, 40), (50, 50, 220), (160, 140, 30)
CANVAS_W = 1920
CANVAS_H = 1080
DISPLAY_WIDTH = CANVAS_W
SIDEBAR_W = 500
PREVIEW_W = CANVAS_W - SIDEBAR_W
BANNER_H = 104
FOOTER_H = 92
BODY_H = CANVAS_H - BANNER_H - FOOTER_H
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
    book_banner: str = ""
    checklist: list[tuple[str, str]] = field(default_factory=list)  # (label, "done"|"current"|"skipped"|"todo")
    hand_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    pages_on_file: str = ""
    pages_session: str = ""
    hand_guard_on: bool = False
    rotation_deg: int = 0
    debug: dict[str, float] = field(default_factory=dict)


def _banner(status: Status, now: float) -> tuple[str, str, tuple[int, int, int]]:
    if status.hand_boxes:
        return "REMOVE HAND", status.stage_title or "hand detected over page", RED
    if status.stage_title:
        if now - status.last_capture_t < 0.8:
            return "SAVED — NEXT", status.stage_title, GREEN
        if status.phase is Phase.SETTLING:
            return "HOLD STILL", status.stage_title, AMBER
        return status.stage_title, status.stage_subtitle, TEAL
    if status.phase is Phase.WAIT_TURN:
        return "TURN PAGE", f"capture {status.captures} saved", GREEN
    if status.phase is Phase.SETTLING:
        return "HOLD STILL", "waiting for focus", AMBER
    if status.captures == 0:
        return "PLACE BOOK", "hold the page still", AMBER
    return "...", "turning", BLUE


def _text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color=(255, 255, 255),
    thickness: int = 2,
    outline: bool = True,
) -> None:
    if outline:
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

    _text(canvas, summary, (24, y_top + int(bar_h * 0.68)), 0.78)

    bar_x0 = int(w * 0.58)
    bar_x1 = w - 24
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


def _draw_sidebar(canvas: np.ndarray, status: Status) -> None:
    """Draw the right-hand black sidebar (checklist, scanned pages, status, key hints) without obscuring the book."""
    x0 = PREVIEW_W
    y0 = BANNER_H
    y1 = BANNER_H + BODY_H
    pad = 24
    tx = x0 + pad

    # Pure black sidebar with subtle vertical divider.
    canvas[y0:y1, x0:CANVAS_W] = (0, 0, 0)
    cv2.line(canvas, (x0 + 1, y0), (x0 + 1, y1), (55, 55, 55), 2)

    y = y0 + 42

    # 1. Book Header
    header = status.book_banner or "BOOK SCANNER"
    for line in textwrap.wrap(header, width=28)[:2]:
        _text(canvas, line, (tx, y), 0.78, color=(180, 245, 255), thickness=2, outline=False)
        y += 32
    y += 6
    cv2.line(canvas, (tx, y), (CANVAS_W - pad, y), (55, 55, 55), 1)
    y += 34

    # 2. Book Checklist (when in --identify mode)
    if status.checklist:
        done_cnt = sum(1 for _, st in status.checklist if st == "done")
        _text(
            canvas,
            f"CHECKLIST ({done_cnt}/{len(status.checklist)})",
            (tx, y),
            0.56,
            color=(145, 145, 145),
            thickness=1,
            outline=False,
        )
        y += 32
        for label, state in status.checklist:
            if state == "done":
                mark, color = "[x]", GREEN
            elif state == "current":
                mark, color = "[>]", AMBER
                cv2.rectangle(canvas, (tx - 8, y - 26), (CANVAS_W - pad + 8, y + 10), (28, 28, 28), -1)
            elif state == "skipped":
                mark, color = "[-]", (130, 130, 130)
            else:
                mark, color = "[ ]", (220, 220, 220)
            _text(canvas, f"{mark} {label}", (tx, y), 0.68, color=color, thickness=2 if state == "current" else 1, outline=False)
            y += 38
        y += 8
        cv2.line(canvas, (tx, y), (CANVAS_W - pad, y), (45, 45, 45), 1)
        y += 34

    # 3. Scanned Pages (DB + Current Session)
    _text(canvas, "SCANNED PAGES", (tx, y), 0.56, color=(145, 145, 145), thickness=1, outline=False)
    y += 30
    if status.pages_on_file:
        _text(canvas, "On file (DB):", (tx, y), 0.58, color=(165, 215, 165), thickness=1, outline=False)
        y += 26
        for line in textwrap.wrap(status.pages_on_file, width=34)[:3]:
            _text(canvas, line, (tx + 8, y), 0.58, color=(230, 230, 230), thickness=1, outline=False)
            y += 26
        y += 6

    session_txt = status.pages_session or (f"{status.captures} capture(s)" if status.captures else "none yet")
    _text(canvas, "This session:", (tx, y), 0.58, color=(165, 205, 255), thickness=1, outline=False)
    y += 26
    for line in textwrap.wrap(session_txt, width=34)[:3]:
        _text(canvas, line, (tx + 8, y), 0.58, color=(235, 235, 235), thickness=1, outline=False)
        y += 26
    y += 10

    # 4. Live settings & optional debug metrics
    cv2.line(canvas, (tx, y), (CANVAS_W - pad, y), (45, 45, 45), 1)
    y += 30
    hg_text = "ON" if status.hand_guard_on else "OFF"
    hg_color = GREEN if status.hand_guard_on else (140, 140, 140)
    _text(canvas, f"Hand guard: {hg_text}", (tx, y), 0.58, color=hg_color, thickness=1, outline=False)
    _text(canvas, f"Rot: {status.rotation_deg} deg", (tx + 230, y), 0.58, color=(190, 190, 190), thickness=1, outline=False)
    y += 30

    if status.debug:
        items = list(status.debug.items())
        for i in range(0, len(items), 2):
            pair = "   ".join(f"{k}={v:.3g}" for k, v in items[i : i + 2])
            _text(canvas, pair, (tx, y), 0.52, color=(170, 170, 170), thickness=1, outline=False)
            y += 24

    # 5. Controls legend anchored at the bottom of the right sidebar
    controls = [
        ("r", "Rotate 90 deg"),
        ("h", "Toggle hand guard"),
        ("f", "Toggle fullscreen"),
        ("c", "Capture now (checklist)"),
        ("Space", "Skip / finish TOC"),
        ("Esc / q", "Save & quit"),
    ]
    cy = y1 - 16 - len(controls) * 24
    if cy > y + 10:
        cv2.line(canvas, (tx, cy - 16), (CANVAS_W - pad, cy - 16), (45, 45, 45), 1)
        for key, desc in controls:
            _text(canvas, key, (tx, cy), 0.52, color=AMBER, thickness=1, outline=False)
            _text(canvas, desc, (tx + 104, cy), 0.52, color=(185, 185, 185), thickness=1, outline=False)
            cy += 24


def render(frame: np.ndarray, status: Status, now: float) -> np.ndarray:
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), np.uint8)
    title, subtitle, color = _banner(status, now)

    # Top banner
    canvas[:BANNER_H] = color
    title_scale = 2.0 if len(title) > 12 else 2.5
    _text(canvas, title, (28, 72), title_scale, thickness=4 if title_scale < 2.4 else 5)
    sub_scale = 0.85
    sub_w = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_DUPLEX, sub_scale, 2)[0][0]
    _text(canvas, subtitle, (max(560, CANVAS_W - sub_w - 32), 68), sub_scale)

    # Unobstructed camera preview centered in the left pane on pure black
    h, w = frame.shape[:2]
    scale = min(PREVIEW_W / max(w, 1), BODY_H / max(h, 1))
    vw = max(1, int(round(w * scale)))
    vh = max(1, int(round(h * scale)))
    view = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_AREA)

    if now - status.last_capture_t < FLASH_S:
        view = cv2.addWeighted(view, 0.5, np.full_like(view, 255), 0.5, 0)
    for x0, y0, x1, y1 in status.hand_boxes:
        p0 = (int(round(x0 * vw)), int(round(y0 * vh)))
        p1 = (int(round(x1 * vw)), int(round(y1 * vh)))
        cv2.rectangle(view, p0, p1, RED, 4)
        _text(view, "HAND", (p0[0] + 4, max(28, p0[1] - 8)), 0.75, color=RED, thickness=2)
    cv2.rectangle(view, (0, 0), (vw - 1, vh - 1), color, 10)

    px = (PREVIEW_W - vw) // 2
    py = BANNER_H + (BODY_H - vh) // 2
    canvas[py : py + vh, px : px + vw] = view

    # Right black sidebar (checklist, scanned pages, status, controls)
    _draw_sidebar(canvas, status)

    # Bottom footer (OCR queue progress bar + temporary red alert banner)
    footer_y = BANNER_H + BODY_H
    flagged_recently = bool(status.flag_text and now - status.flag_t < FLAG_SHOW_S)
    if flagged_recently:
        alert_h = 40
        canvas[footer_y : footer_y + alert_h] = RED
        _text(canvas, status.flag_text[:115], (24, footer_y + 28), 0.72)
        canvas[footer_y + alert_h :] = (32, 32, 32)
        _draw_queue_bar(canvas, status, footer_y + alert_h, FOOTER_H - alert_h)
    else:
        canvas[footer_y:] = (32, 32, 32)
        _draw_queue_bar(canvas, status, footer_y + 18, FOOTER_H - 36)

    return canvas


def _macos_screen_rect() -> tuple[int, int, int, int]:
    """Return (x, y, width, height) of the usable macOS screen in top-left coordinates."""
    try:
        import AppKit

        screen = AppKit.NSScreen.mainScreen()
        if screen is not None:
            full = screen.frame()
            vis = screen.visibleFrame()
            x = int(round(vis.origin.x))
            top_y = int(round(full.size.height - (vis.origin.y + vis.size.height)))
            w = int(round(vis.size.width))
            h = int(round(vis.size.height))
            if w > 320 and h > 240:
                return x, max(0, top_y), w, h
    except Exception:
        pass
    return 0, 25, 1440, 875


class Window:
    NAME = "pageturn  (f: fullscreen, r: rotate, h: hand-guard, Space: next/skip, Esc: quit)"

    def __init__(self, fullscreen: bool = True) -> None:
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        self._fullscreen = fullscreen
        self._applied_initial = False
        self.last_key = -1
        self._apply_fullscreen(fullscreen)

    def _apply_fullscreen(self, enabled: bool) -> None:
        try:
            if sys.platform == "darwin":
                # macOS OpenCV's WND_PROP_FULLSCREEN enters a Cocoa Space that renders black in OpenCV 5.x;
                # sizing a normal window to the full usable screen fills the monitor reliably with live video.
                sx, sy, sw, sh = _macos_screen_rect()
                if enabled:
                    cv2.resizeWindow(self.NAME, sw, sh)
                    cv2.moveWindow(self.NAME, sx, sy)
                else:
                    ww, wh = int(sw * 0.78), int(sh * 0.78)
                    cv2.resizeWindow(self.NAME, ww, wh)
                    cv2.moveWindow(self.NAME, sx + (sw - ww) // 2, sy + (sh - wh) // 2)
            else:
                mode = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, mode)
        except cv2.error:
            pass

    def toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        self._apply_fullscreen(self._fullscreen)

    def show(self, image: np.ndarray) -> bool:
        """Draw the image; return False when the operator asks to quit."""
        cv2.imshow(self.NAME, image)
        if not self._applied_initial:
            self._applied_initial = True
            self._apply_fullscreen(self._fullscreen)
        key = cv2.waitKey(1) & 0xFF
        self.last_key = key
        return key not in (27, ord("q"))

    def close(self) -> None:
        cv2.destroyAllWindows()
