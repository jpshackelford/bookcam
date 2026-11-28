"""The run loop: frames in, cues out, captured pages handed to the OCR pipeline."""

import csv
import time
from pathlib import Path

import numpy as np

from .cues import Cues
from .detector import DetectorConfig, Observation, PageDetector
from .metrics import FrameAnalyzer, Roi, change_fraction, crop_roi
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
        self.status = Status()
        self._trace_file = open(trace_path, "w", newline="") if trace_path else None
        self._trace = csv.writer(self._trace_file) if self._trace_file else None
        if self._trace:
            self._trace.writerow(["t", "change", "sharpness", "ink", "novelty", "paper", "phase"])

    def on_result(self, record: CaptureRecord) -> None:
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
            change = 0.0 if previous_small is None else change_fraction(previous_small, analysis.small)
            previous_small = analysis.small
            novelty = None if captured_small is None else change_fraction(captured_small, analysis.small)

            capture = self.detector.update(
                Observation(frame.t, change, analysis.sharpness, analysis.ink, novelty, payload=(frame.image, analysis.small), paper=analysis.paper)
            )
            if capture:
                image, small = capture.payload
                captured_small = small
                index = self.detector.captures
                self.cues.play("turn")
                self.pipeline.submit(index, crop_roi(image, self.roi) if self.crop else image,
                                     capture.sharpness, capture.low_confidence)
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
                                     "ref": self.detector.reference or 0.0, "ink": analysis.ink, "paper": analysis.paper}
            if self.window and not self.window.show(render(frame.image, self.status, time.monotonic())):
                break
            if self.idle_exit_s and time.monotonic() - last_activity > self.idle_exit_s:
                print(f"No new page for {self.idle_exit_s:.0f}s; finishing.")
                break

    def close(self) -> None:
        if self._trace_file:
            self._trace_file.close()
        if self.window:
            self.window.close()
