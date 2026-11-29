"""Decides when a freshly turned page is still, in focus, and ready to be captured.

Pure logic over numbers (no OpenCV), so it can be tested with synthetic sequences.

Phases:
    WAIT_TURN  page was just captured; waiting for the operator to start turning
    MOVING     the scene is changing (page or hand moving)
    SETTLING   the scene is still; waiting for autofocus/exposure to finish
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Phase(Enum):
    WAIT_TURN = "wait_turn"
    MOVING = "moving"
    SETTLING = "settling"


@dataclass(frozen=True)
class DetectorConfig:
    # Motion: fraction of pixels that changed between consecutive frames.
    motion_threshold: float = 0.010  # at or above: moving
    still_threshold: float = 0.004  # at or below: still (hysteresis between the two)
    turn_motion_s: float = 0.10  # motion needed in WAIT_TURN to count as the start of a turn
    turn_peak: float = 0.08  # peak single-frame change for a fast turn...
    turn_motion_total: float = 0.45  # ...or cumulative change integrated across a slower turn
    novelty_threshold: float = 0.04  # settled page must also differ this much from the last capture
    # Settling.
    min_still_s: float = 0.15
    plateau_s: float = 0.15  # window in which sharpness must be flat
    plateau_min_samples: int = 3
    plateau_tolerance: float = 0.04  # allowed relative spread of sharpness in that window
    peak_window_s: float = 1.0
    peak_tolerance: float = 0.05  # current sharpness must be this close to the recent best
    min_relative_sharpness: float = 0.70  # versus the running reference from earlier pages
    blank_ink_level: float = 20.0  # below this ink contrast (gray levels) the page has no text
    max_settle_s: float = 3.0  # accept the best frame seen after this long
    reference_alpha: float = 0.3
    min_paper_fraction: float = 0.25  # below this, assume empty desk or non-page surface


@dataclass(frozen=True)
class Observation:
    t: float
    change: float  # vs previous frame
    sharpness: float
    ink: float  # see metrics.ink_contrast
    novelty: float | None  # vs last captured frame; None before the first capture
    payload: Any = None  # opaque (the frame); the detector hands back the sharpest one
    paper: float = 1.0  # see metrics.paper_fraction (default 1.0 for pure numeric tests)
    allow_non_paper: bool = False  # True for dark/colored book covers and spines
    update_reference: bool = True  # False during cover/spine capture so sharpness ref stays page-calibrated
    hand_present: bool = False  # True when a hand/finger is detected over the page


@dataclass(frozen=True)
class Capture:
    payload: Any
    t: float
    sharpness: float
    reason: str  # "settled" or "timeout"
    settle_s: float
    low_confidence: bool  # True when accepted on timeout


class PageDetector:
    def __init__(self, config: DetectorConfig = DetectorConfig()):
        self.cfg = config
        self.phase = Phase.MOVING
        self.reference: float | None = None
        self.captures = 0
        self._moving_flag = True
        self._prev_t: float | None = None
        self._frame_interval = 0.0
        self._motion_time = 0.0
        self._motion_sum = 0.0
        self._peak = 0.0
        self._consecutive_plateau_timeouts = 0
        self._reset_settle()

    def _reset_settle(self) -> None:
        self._settle_start: float | None = None
        self._recent: deque[tuple[float, float]] = deque()
        self._best: Observation | None = None

    def _update_motion_flag(self, change: float) -> bool:
        if change >= self.cfg.motion_threshold:
            self._moving_flag = True
        elif change <= self.cfg.still_threshold:
            self._moving_flag = False
        return self._moving_flag

    def update(self, obs: Observation) -> Capture | None:
        cfg = self.cfg
        dt = 0.0 if self._prev_t is None else obs.t - self._prev_t
        self._prev_t = obs.t
        if dt > 0:
            self._frame_interval = dt if self._frame_interval == 0 else 0.8 * self._frame_interval + 0.2 * dt
        moving = self._update_motion_flag(obs.change)

        if self.phase is Phase.WAIT_TURN:
            if moving:
                self._motion_time += dt
                self._motion_sum += obs.change
                self._peak = max(self._peak, obs.change)
                if self._motion_time >= cfg.turn_motion_s:
                    self.phase = Phase.MOVING
            else:
                self._motion_time = 0.0
                self._motion_sum = 0.0
                self._peak = 0.0
            return None

        self._motion_sum += obs.change
        self._peak = max(self._peak, obs.change)

        has_page = obs.allow_non_paper or obs.paper >= cfg.min_paper_fraction
        if self.phase is Phase.MOVING:
            if not moving and has_page:
                self.phase = Phase.SETTLING
                self._reset_settle()
                self._settle_start = obs.t
            else:
                return None

        if moving or not has_page:
            self.phase = Phase.MOVING
            self._reset_settle()
            return None
        return self._settle(obs)

    def _settle(self, obs: Observation) -> Capture | None:
        cfg = self.cfg
        assert self._settle_start is not None
        if obs.hand_present:
            # Never keep a hand-occluded frame as _best and never time out while a hand is present.
            self._reset_settle()
            self._settle_start = obs.t
            return None
        self._recent.append((obs.t, obs.sharpness))
        while obs.t - self._recent[0][0] > cfg.peak_window_s:
            self._recent.popleft()
        if self._best is None or obs.sharpness > self._best.sharpness:
            self._best = obs

        settle_s = obs.t - self._settle_start
        if settle_s < cfg.min_still_s:
            return None
        if not self._is_new_page(obs):
            self.phase = Phase.WAIT_TURN
            self._motion_time = 0.0
            self._motion_sum = 0.0
            self._peak = 0.0
            self._reset_settle()
            return None

        if self._is_ready(obs):
            return self._capture(obs, "settled", settle_s, low_confidence=False)
        if settle_s >= cfg.max_settle_s:
            return self._capture(obs, "timeout", settle_s, low_confidence=True)
        return None

    def _is_new_page(self, obs: Observation) -> bool:
        if self.captures == 0:
            return True
        turned = self._peak >= self.cfg.turn_peak or self._motion_sum >= self.cfg.turn_motion_total
        if not turned:
            return False
        if obs.ink < self.cfg.blank_ink_level:
            return True  # blank-to-blank turns have low novelty after settling
        return (obs.novelty or 0.0) >= self.cfg.novelty_threshold

    def _plateau_window(self, obs: Observation) -> list[float] | None:
        cfg = self.cfg
        # At low frame rates the window must still span enough frames to judge flatness.
        window_s = max(cfg.plateau_s, 1.2 * cfg.plateau_min_samples * self._frame_interval)
        window = [s for t, s in self._recent if obs.t - t <= window_s]
        if len(window) < cfg.plateau_min_samples:
            return None
        top = max(window)
        if top <= 0 or (top - min(window)) / top > cfg.plateau_tolerance:
            return None
        best_recent = max(s for _, s in self._recent)
        if obs.sharpness < (1 - cfg.peak_tolerance) * best_recent:
            return None
        return window

    def _is_ready(self, obs: Observation) -> bool:
        window = self._plateau_window(obs)
        if window is None:
            return False
        if self.reference is not None and obs.ink >= self.cfg.blank_ink_level:
            median = sorted(window)[len(window) // 2]
            if median / self.reference < self.cfg.min_relative_sharpness:
                return False
        return True

    def _capture(self, obs: Observation, reason: str, settle_s: float, low_confidence: bool) -> Capture:
        best = self._best
        assert best is not None
        has_text = best.ink >= self.cfg.blank_ink_level
        if not low_confidence:
            self._consecutive_plateau_timeouts = 0
            if has_text and best.update_reference:
                alpha = self.cfg.reference_alpha
                self.reference = best.sharpness if self.reference is None else (
                    (1 - alpha) * self.reference + alpha * best.sharpness
                )
        elif has_text and best.update_reference and self._plateau_window(obs) is not None:
            # If two consecutive pages sit completely steady below an anomalously high reference
            # (e.g. a glossy cover set reference too high before opening to normal paper spreads),
            # recalibrate instead of timing out for the rest of the book.
            self._consecutive_plateau_timeouts += 1
            if self._consecutive_plateau_timeouts >= 2:
                self.reference = best.sharpness
                self._consecutive_plateau_timeouts = 0
        else:
            self._consecutive_plateau_timeouts = 0
        self.captures += 1
        self.phase = Phase.WAIT_TURN
        self._motion_time = 0.0
        self._motion_sum = 0.0
        self._peak = 0.0
        self._reset_settle()
        return Capture(best.payload, obs.t, best.sharpness, reason, settle_s, low_confidence)
