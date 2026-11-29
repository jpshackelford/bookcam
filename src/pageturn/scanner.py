"""The run loop: frames in, cues out, captured pages handed to the OCR pipeline."""

import csv
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .cues import Cues
from .detector import DetectorConfig, Observation, PageDetector, Phase
from .hands import rotate_box_cw
from .library import format_page_ranges
from .metadata import FRONTMATTER_ROLES, IDENTIFY_STAGES, IdentifyStage, is_end_of_toc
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
        identify: bool = False,
        library=None,
        hand_detector=None,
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

        self.identify = identify
        self.library = library
        self._stage_lock = threading.Lock()
        self._stage_idx = 0 if identify else len(IDENTIFY_STAGES)
        self._checklist: dict[str, str] = {s.role: "todo" for s in IDENTIFY_STAGES}
        self._toc_count = 0
        self._book_id: int | None = None
        self._book_banner = "NEW BOOK CHECKLIST" if identify else ""
        self._pages_on_file = ""
        self._session_labels: list[str] = []
        if identify and IDENTIFY_STAGES[0].allow_non_paper:
            # Wait for the operator to place the cover (or press 'c') rather than capturing an empty desk.
            self.detector.phase = Phase.WAIT_TURN

        self.hand_detector = hand_detector
        self.hand_guard_enabled = hand_detector is not None and getattr(hand_detector, "available", True)
        self._hand_boxes = []
        self._last_hand_check_t = -1e9

        self.status = Status()
        self._trace_file = open(trace_path, "w", newline="") if trace_path else None
        self._trace = csv.writer(self._trace_file) if self._trace_file else None
        if self._trace:
            self._trace.writerow(["t", "change", "sharpness", "ink", "novelty", "paper", "hand", "phase"])

    @property
    def current_stage(self) -> IdentifyStage | None:
        with self._stage_lock:
            if self._stage_idx < len(IDENTIFY_STAGES):
                return IDENTIFY_STAGES[self._stage_idx]
            return None

    @property
    def current_role(self) -> str:
        stage = self.current_stage
        return stage.role if stage is not None else "body"

    def _checklist_snapshot(self) -> tuple[list[tuple[str, str]], str, str, str]:
        with self._stage_lock:
            session_summary = format_page_ranges(self._session_labels)
            if not self.identify:
                return [], self._book_banner, self._pages_on_file, session_summary
            cur_role = IDENTIFY_STAGES[self._stage_idx].role if self._stage_idx < len(IDENTIFY_STAGES) else None
            items: list[tuple[str, str]] = []
            for s in IDENTIFY_STAGES:
                label = s.title.title()
                if s.role == "toc" and self._toc_count > 0:
                    label = f"{label} ({self._toc_count}p)"
                st = self._checklist.get(s.role, "todo")
                if cur_role is not None and s.role == cur_role and st != "done":
                    st = "current"
                items.append((label, st))
            return items, self._book_banner, self._pages_on_file, session_summary

    def _skip_completed_stages_locked(self) -> None:
        while self._stage_idx < len(IDENTIFY_STAGES):
            role = IDENTIFY_STAGES[self._stage_idx].role
            if self._checklist.get(role) == "done":
                self._stage_idx += 1
            else:
                break

    def advance_stage(self, reason: str = "skipped") -> None:
        with self._stage_lock:
            if self._stage_idx >= len(IDENTIFY_STAGES):
                return
            stage = IDENTIFY_STAGES[self._stage_idx]
            if reason in ("captured", "done"):
                self._checklist[stage.role] = "done"
            elif self._checklist.get(stage.role) != "done":
                self._checklist[stage.role] = "skipped"
            self.pipeline.checklist_state = dict(self._checklist)
            self._stage_idx += 1
            self._skip_completed_stages_locked()
            nxt = IDENTIFY_STAGES[self._stage_idx] if self._stage_idx < len(IDENTIFY_STAGES) else None
        if nxt is not None:
            print(f"Book ID: {stage.role} {reason} -> next: {nxt.title} ({nxt.subtitle})")
            if self.detector.captures == 0 and not nxt.allow_non_paper:
                self.detector.phase = Phase.MOVING
        else:
            print(f"Book ID: {stage.role} {reason} -> starting body pages.")
            if self.detector.captures == 0:
                self.detector.phase = Phase.MOVING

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

    @staticmethod
    def _spoken_flag_label(record: CaptureRecord) -> str:
        """Human-meaningful description for spoken flag alerts (never raw capture index when avoidable)."""
        role_names = {
            "front_cover": "front cover",
            "back_cover": "back cover",
            "spine": "spine",
            "title_page": "title page",
            "copyright_page": "copyright page",
            "toc": "table of contents",
        }
        if record.role in role_names:
            return f"Check {role_names[record.role]}"
        lbls = sorted(set(record.labels))
        if len(lbls) >= 2:
            return f"Check pages {lbls[0]} to {lbls[-1]}"
        if len(lbls) == 1:
            return f"Check page {lbls[0]}"
        raw_lbls = list(dict.fromkeys(record.all_labels))
        if len(raw_lbls) >= 2:
            return f"Check pages {raw_lbls[0]} to {raw_lbls[-1]}"
        if len(raw_lbls) == 1:
            return f"Check page {raw_lbls[0]}"
        return f"Check capture {record.index}"

    def on_result(self, record: CaptureRecord) -> None:
        # Spine text is printed sideways (90°), so never let a spine capture flip the book orientation.
        if record.role != "spine" and record.result is not None and record.result.rotation_cw:
            with self._orient_lock:
                if self._auto_orient:
                    used_cw = self._capture_cw.get(record.index, 0)
                    target_cw = (used_cw + record.result.rotation_cw) % 4
                    if target_cw != self._cw_steps or not self._orientation_detected:
                        self._cw_steps = target_cw
                        self._orientation_detected = True
                        print(f"Auto-orientation updated: rotating preview and captures {target_cw * 90}°")
        if record.result is not None and record.all_labels:
            with self._stage_lock:
                self._session_labels.extend(record.all_labels)
        if self.identify and record.result is not None:
            self._handle_identify_ocr(record)
        if record.needs_attention:
            now = time.monotonic()
            self.status.flag_text = f"CHECK {self._spoken_flag_label(record)[6:]}: {record.issues[-1]}"
            self.status.flag_t = now
            self.cues.play("flag")
        role_note = "" if record.role == "body" else f" [{record.role}]"
        print(f"[{record.index:04d}]{role_note} read in {record.ocr_seconds:.1f}s"
              + (f"  FLAGGED: {'; '.join(record.issues)}" if record.issues else ""))

    def _handle_identify_ocr(self, record: CaptureRecord) -> None:
        assert record.result is not None
        # 1. Check SQLite library to recognize a known book on early frontmatter captures.
        if self.library is not None and record.role in FRONTMATTER_ROLES:
            with self._stage_lock:
                already_matched = self._book_id is not None
            if not already_matched and record.result.full_text.strip():
                found = self.library.identify_book(record.result.full_text)
                if found is not None:
                    entry, why = found
                    with self._stage_lock:
                        self._book_id = entry.id
                        self.pipeline.book_id = entry.id
                        for r, st in entry.checklist.items():
                            if st == "done":
                                self._checklist[r] = "done"
                        self.pipeline.checklist_state = dict(self._checklist)
                        self._book_banner = f"KNOWN: {entry.display_title}"
                        self._pages_on_file = entry.scanned_pages
                        self._skip_completed_stages_locked()
                        done_all = self._stage_idx >= len(IDENTIFY_STAGES)
                    print(f"Library match ({why}): {entry.display_title} (book #{entry.id}, {entry.body_captures} prior body captures)")
                    if done_all:
                        print("All checklist items already on file -> ready for body pages.")
                        self.cues.say("Recognized book. Ready for body pages.", delay_s=0.35)
                    else:
                        self.cues.say("Recognized book.", delay_s=0.35)

        # 2. Automatic end-of-TOC detection during multi-page TOC capture.
        if record.role == "toc":
            with self._stage_lock:
                seen = self._toc_count
            if is_end_of_toc(record.result, seen):
                self.pipeline.reclassify_role(record.index, "body")
                with self._stage_lock:
                    self._checklist["toc"] = "done"
                    self.pipeline.checklist_state = dict(self._checklist)
                    self._stage_idx = len(IDENTIFY_STAGES)
                print(f"[{record.index:04d}] End of table of contents detected -> reclassified as body page; starting body scan.")
                self.cues.say("Table of contents complete.", delay_s=0.35)
            else:
                with self._stage_lock:
                    self._toc_count += 1

    def _submit_capture(self, image: np.ndarray, sharpness: float, low_confidence: bool, note: str) -> None:
        index = self.detector.captures
        role = self.current_role
        self.cues.play("turn")
        used_cw = self.cw_steps
        with self._orient_lock:
            self._capture_cw[index] = used_cw
        out_image = crop_roi(image, self.roi) if self.crop else image
        out_image = rotate_cw(out_image, used_cw)
        self.pipeline.submit(index, out_image, sharpness, low_confidence, role=role)
        self.status.last_capture_t = time.monotonic()
        role_label = "" if role == "body" else f" [{role}]"
        print(f"[{index:04d}]{role_label} {note}")
        stage = self.current_stage
        if stage is not None and not stage.multi:
            self.advance_stage(reason="captured")

    def run(self) -> None:
        previous_small: np.ndarray | None = None
        captured_small: np.ndarray | None = None
        last_activity = time.monotonic()
        self.cues.play("start")
        if self.current_stage is not None:
            s = self.current_stage
            print(f"Book ID mode: {s.title} — {s.subtitle} (press 'c' to capture now, Space/Enter to skip)")
        for frame in self.source.frames():
            analysis = self.analyzer.analyze(frame.image)
            self._maybe_probe_orientation(frame.image, analysis.paper, analysis.ink)
            change = 0.0 if previous_small is None else change_fraction(previous_small, analysis.small)
            previous_small = analysis.small
            novelty = None if captured_small is None else change_fraction(captured_small, analysis.small)

            stage = self.current_stage
            role = stage.role if stage else "body"
            allow_non_paper = bool(stage and stage.allow_non_paper)
            check_hand = (
                self.hand_guard_enabled
                and self.hand_detector is not None
                and role != "spine"
                and self.detector.phase is not Phase.WAIT_TURN
                and (self.detector.phase is Phase.SETTLING or change <= self.detector.cfg.still_threshold)
            )
            if check_hand:
                now_m = time.monotonic()
                # Check every candidate settling frame when clean so no occluded frame can enter _best;
                # while a hand is already flagged, re-check at ~12 Hz until it leaves.
                if not self._hand_boxes or (now_m - self._last_hand_check_t) >= 0.08:
                    self._hand_boxes = self.hand_detector.detect(frame.image)
                    self._last_hand_check_t = now_m
            else:
                self._hand_boxes = []
            hand_present = bool(self._hand_boxes)

            capture = self.detector.update(
                Observation(
                    frame.t, change, analysis.sharpness, analysis.ink, novelty,
                    payload=(frame.image, analysis.small),
                    paper=analysis.paper,
                    allow_non_paper=allow_non_paper,
                    update_reference=not allow_non_paper,
                    hand_present=hand_present,
                )
            )
            if capture:
                self._hand_boxes = []
                image, small = capture.payload
                captured_small = small
                last_activity = time.monotonic()
                self._submit_capture(
                    image, capture.sharpness, capture.low_confidence,
                    f"captured {capture.settle_s:.2f}s after the page stopped ({capture.reason})",
                )

            if self._trace:
                self._trace.writerow([f"{frame.t:.3f}", f"{change:.5f}", f"{analysis.sharpness:.1f}", f"{analysis.ink:.1f}",
                                      "" if novelty is None else f"{novelty:.5f}", f"{analysis.paper:.3f}",
                                      int(hand_present), self.detector.phase.value])

            stage = self.current_stage
            self.status.phase = self.detector.phase
            self.status.captures = self.detector.captures
            self.status.ocr_queued = self.pipeline.queued
            self.status.ocr_done = self.pipeline.processed
            self.status.pending = self.pipeline.pending
            self.status.flagged = self.pipeline.flagged_count
            self.status.stage_title = stage.title if stage else ""
            self.status.stage_subtitle = stage.subtitle if stage else ""
            (
                self.status.checklist,
                self.status.book_banner,
                self.status.pages_on_file,
                self.status.pages_session,
            ) = self._checklist_snapshot()
            steps = self.cw_steps
            self.status.hand_guard_on = self.hand_guard_enabled
            self.status.rotation_deg = steps * 90
            self.status.hand_boxes = [
                rotate_box_cw((b.x0, b.y0, b.x1, b.y1), steps) for b in self._hand_boxes
            ]
            if self.debug:
                self.status.debug = {"change": change, "sharp": analysis.sharpness,
                                     "ref": self.detector.reference or 0.0, "ink": analysis.ink,
                                     "paper": analysis.paper, "hand": float(len(self._hand_boxes)),
                                     "rot": float(steps * 90)}
            if self.window:
                preview = rotate_cw(frame.image, self.cw_steps)
                if not self.window.show(render(preview, self.status, time.monotonic())):
                    break
                key = getattr(self.window, "last_key", -1)
                if key == ord("r"):
                    self.rotate_90()
                elif key == ord("f") and hasattr(self.window, "toggle_fullscreen"):
                    self.window.toggle_fullscreen()
                elif key == ord("h") and self.hand_detector is not None:
                    self.hand_guard_enabled = not self.hand_guard_enabled
                    if not self.hand_guard_enabled:
                        self._hand_boxes = []
                    print(f"Hand guard: {'ON' if self.hand_guard_enabled else 'OFF'}")
                elif key in (32, 13, 10) and self.current_stage is not None:
                    self.advance_stage(reason="done" if self.current_stage.multi else "skipped")
                elif key == ord("c") and self.current_stage is not None:
                    self.detector.captures += 1
                    self.detector.phase = Phase.WAIT_TURN
                    captured_small = analysis.small
                    last_activity = time.monotonic()
                    self._submit_capture(frame.image, analysis.sharpness, False, "captured manually (key 'c')")
            if self.idle_exit_s and time.monotonic() - last_activity > self.idle_exit_s:
                print(f"No new page for {self.idle_exit_s:.0f}s; finishing.")
                break

    def close(self) -> None:
        if self._trace_file:
            self._trace_file.close()
        if self.window:
            self.window.close()
