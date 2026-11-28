"""Visual cues: a big color banner and border that an operator can read from the corner of the eye."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import Phase

GREEN, AMBER, BLUE, RED = (60, 200, 60), (0, 170, 255), (190, 120, 40), (50, 50, 220)
DISPLAY_WIDTH = 1100
BANNER_H = 120
FOOTER_H = 70
FLASH_S = 0.2
FLAG_SHOW_S = 8.0


@dataclass
class Status:
    phase: Phase = Phase.MOVING
    captures: int = 0
    pending: int = 0
    last_capture_t: float = -1e9
    flag_text: str = ""
    flag_t: float = -1e9
    debug: dict[str, float] = field(default_factory=dict)


def _banner(status: Status) -> tuple[str, str, tuple[int, int, int]]:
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


def render(frame: np.ndarray, status: Status, now: float) -> np.ndarray:
    h, w = frame.shape[:2]
    view = cv2.resize(frame, (DISPLAY_WIDTH, round(h * DISPLAY_WIDTH / w)), interpolation=cv2.INTER_AREA)
    title, subtitle, color = _banner(status)

    if now - status.last_capture_t < FLASH_S:
        view = cv2.addWeighted(view, 0.5, np.full_like(view, 255), 0.5, 0)
    cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), color, 14)

    canvas = np.zeros((BANNER_H + view.shape[0] + FOOTER_H, view.shape[1], 3), np.uint8)
    canvas[:BANNER_H] = color
    canvas[BANNER_H : BANNER_H + view.shape[0]] = view
    _text(canvas, title, (24, 78), 2.6, thickness=5)
    _text(canvas, subtitle, (view.shape[1] - 330, 74), 0.9)

    footer_y = BANNER_H + view.shape[0]
    flagged_recently = status.flag_text and now - status.flag_t < FLAG_SHOW_S
    if flagged_recently:
        canvas[footer_y:] = RED
        _text(canvas, status.flag_text[:70], (16, footer_y + 45), 0.9)
    else:
        canvas[footer_y:] = (40, 40, 40)
        _text(canvas, f"captured {status.captures}   reading {status.pending}", (16, footer_y + 45), 0.9)
    if status.debug:
        info = "  ".join(f"{k}={v:.3g}" for k, v in status.debug.items())
        _text(canvas, info, (16, BANNER_H + 30), 0.6)
    return canvas


class Window:
    NAME = "pageturn  (r: rotate, Esc: quit)"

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
