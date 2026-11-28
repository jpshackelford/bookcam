"""The run loop: frames in, cues out, captured pages handed to the OCR pipeline."""

import csv
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .cues import Cues
from .detector import DetectorConfig, Observation, PageDetector
from .metrics import FrameAnalyzer, Roi, change_fraction, crop_roi, rotate_cw
from .pipeline import CaptureRecord, Pipeline
from .ui import Status, Window, render


class Scanner:
    def __init__(
        self,
        source,
        pipeline: Pipeline,
        cues: Cues,
        window: Window | None,
        config: DetectorConfig,
        roi: Roi | None = None,
        crop: bool = False,
        debug: bool = False,
        trace_path: Path | None = None,
        idle_exit_s: float = 0.0,
        rotate: int | None = None,
        orientation_detector: Callable[[np.ndarray], int | None] | None = None,
    ):
        self.source = source
        self.pipeline = pipeline
        self.cues = cues
        self.window = window
        self.analyzer = FrameAnalyzer(roi)
        self.detector = PageDetector(config)
        self.roi = roi
        self.crop = crop
        self.debug = debug
        self.idle_exit_s = idle_exit_s
        self.orientation_detector = orientation_detector
        self._orient_lock = threading.Lock()
        self._auto_orient = rotate is None
        self._cw_steps = 0 if rotate is None else (rotate // 90) % 4
        self._orientation_detected = rotate is not None
        self._probing = False
        self._last_probe_t = -1e9
        self._capture_cw: dict[int, int] = {}
        self.status = Status()
        self._trace_file = open(trace_path, "w", newline="") if trace_path else None
        self._trace = csv.writer(self._trace_file) if self._trace_file else None
        if self._trace:
            self._trace.writerow(["t", "change", "sharpness", "ink", "novelty", "paper", "phase"])

    @property
    def cw_steps(self) -> int:
        with self._orient_lock:
            return self._cw_steps

    def rotate_90(self) -> None:
        with self._orient_lock:
            self._cw_steps = (self._cw_steps + 1) % 4
            self._orientation_detected = True
            deg = self._cw_steps * 90
        print(f"Display/capture rotation set to {deg}°")

    def _maybe_probe_orientation(self, frame_image: np.ndarray, paper: float, ink: float) -> None:
        if self.orientation_detector is None:
            return
        cfg = self.detector.cfg
        if paper < cfg.min_paper_fraction or ink < cfg.blank_ink_level:
            return
        now = time.monotonic()
        with self._orient_lock:
            if not self._auto_orient or self._orientation_detected or self._probing or now - self._last_probe_t < 0.4:
                return
            self._probing = True
            self._last_probe_t = now
        frame_copy = frame_image.copy()

        def _probe() -> None:
            try:
                assert self.orientation_detector is not None
                detected = self.orientation_detector(frame_copy)
            except Exception:
                detected = None
            with self._orient_lock:
                self._probing = False
                if detected is not None and self._auto_orient and not self._orientation_detected:
                    self._cw_steps = detected % 4
                    self._orientation_detected = True
                    deg = self._cw_steps * 90
                    if deg:
                        print(f"Auto-orientation: rotating preview and captures {deg}°")

        threading.Thread(target=_probe, name="orient-probe", daemon=True).start()

    def on_result(self, record: CaptureRecord) -> None:
        if record.result is not None and record.result.rotation_cw:
            with self._orient_lock:
                if self._auto_orient:
                    used_cw = self._capture_cw.get(record.index, 0)
                    target_cw = (used_cw + record.result.rotation_cw) % 4
                    if target_cw != self._cw_steps or not self._orientation_detected:
                        self._cw_steps = target_cw
                        self._orientation_detected = True
                        print(f"Auto-orientation updated: rotating preview and captures {target_cw * 90}°")
        if record.needs_attention:
            self.status.flag_text = f"CHECK capture {record.index}: {record.issues[-1]}"
            self.status.flag_t = time.monotonic()
            self.cues.play("flag")
            self.cues.say(f"Check page {record.index}")
        print(f"[{record.index:04d}] read in {record.ocr_seconds:.1f}s"
              + (f"  FLAGGED: {'; '.join(record.issues)}" if record.issues else ""))

    def run(self) -> None:
        previous_small: np.ndarray | None = None
        captured_small: np.ndarray | None = None
        last_activity = time.monotonic()
        self.cues.play("start")
        for frame in self.source.frames():
            analysis = self.analyzer.analyze(frame.image)
            self._maybe_probe_orientation(frame.image, analysis.paper, analysis.ink)
            change = 0.0 if previous_small is None else change_fraction(previous_small, analysis.small)
            previous_small = analysis.small
            novelty = None if captured_small is None else change_fraction(captured_small, analysis.small)

            capture = self.detector.update(
                Observation(
                    frame.t, change, analysis.sharpness, analysis.ink, novelty,
                    payload=(frame.image, analysis.small), paper=analysis.paper,
                )
            )
            if capture:
                image, small = capture.payload
                captured_small = small
                index = self.detector.captures
                self.cues.play("turn")
                used_cw = self.cw_steps
                with self._orient_lock:
                    self._capture_cw[index] = used_cw
                out_image = crop_roi(image, self.roi) if self.crop else image
                out_image = rotate_cw(out_image, used_cw)
                self.pipeline.submit(index, out_image, capture.sharpness, capture.low_confidence)
                self.status.last_capture_t = time.monotonic()
                last_activity = time.monotonic()
                print(f"[{index:04d}] captured {capture.settle_s:.2f}s after the page stopped ({capture.reason})")

            if self._trace:
                self._trace.writerow([f"{frame.t:.3f}", f"{change:.5f}", f"{analysis.sharpness:.1f}", f"{analysis.ink:.1f}",
                                      "" if novelty is None else f"{novelty:.5f}", f"{analysis.paper:.3f}", self.detector.phase.value])
            self.status.phase = self.detector.phase
            self.status.captures = self.detector.captures
            self.status.pending = self.pipeline.pending
            if self.debug:
                self.status.debug = {"change": change, "sharp": analysis.sharpness,
                                     "ref": self.detector.reference or 0.0, "ink": analysis.ink,
                                     "paper": analysis.paper, "rot": float(self.cw_steps * 90)}
            if self.window:
                preview = rotate_cw(frame.image, self.cw_steps)
                if not self.window.show(render(preview, self.status, time.monotonic())):
                    break
                if getattr(self.window, "last_key", -1) == ord("r"):
                    self.rotate_90()
            if self.idle_exit_s and time.monotonic() - last_activity > self.idle_exit_s:
                print(f"No new page for {self.idle_exit_s:.0f}s; finishing.")
                break

    def close(self) -> None:
        if self._trace_file:
            self._trace_file.close()
        if self.window:
            self.window.close()
