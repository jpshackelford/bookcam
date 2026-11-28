"""Background OCR: save each captured frame, read it, run sanity checks, write results."""

import difflib
import json
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .metrics import rotate_cw
from .ocr import OcrBackend, OcrResult

MIN_AGREEMENT = 0.97  # word-level similarity required between primary and verifier


@dataclass
class CaptureRecord:
    index: int
    image_path: Path
    sharpness: float
    low_confidence_capture: bool
    result: OcrResult | None = None
    verifier_result: OcrResult | None = None
    issues: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ocr_seconds: float = 0.0

    @property
    def needs_attention(self) -> bool:
        return bool(self.issues)

    @property
    def labels(self) -> list[int]:
        if self.result is None:
            return []
        return [int(p.label) for p in self.result.pages if p.label is not None]


def _words(result: OcrResult) -> list[str]:
    return re.findall(r"\w+", result.full_text.lower())


def agreement(a: OcrResult, b: OcrResult) -> float:
    wa, wb = _words(a), _words(b)
    if not wa and not wb:
        return 1.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def _page_range(record: CaptureRecord) -> tuple[int, int, bool] | None:
    """Effective (first_page, last_page, has_missing_label) for a capture, inferring a missing spread label."""
    if record.result is None or not record.labels:
        return None
    pages = record.result.pages
    if len(pages) == 2:
        left = int(pages[0].label) if pages[0].label is not None else None
        right = int(pages[1].label) if pages[1].label is not None else None
        if left is not None and right is not None:
            return (min(left, right), max(left, right), False)
        if left is not None:
            return (left, left + 1, True)
        assert right is not None
        return (right - 1, right, True)
    return (min(record.labels), max(record.labels), False)


def sequence_check(previous: CaptureRecord | None, current: CaptureRecord) -> tuple[str | None, str | None]:
    """Compare consecutive captures, returning (issue, note).

    Tolerates a missing label on one side of a spread or a blank facing page; flags backwards/repeated
    pages and jumps past a spread.
    """
    if previous is None:
        return None, None
    prev_range = _page_range(previous)
    curr_range = _page_range(current)
    if prev_range is None or curr_range is None:
        return None, None
    _, prev_last, prev_missing = prev_range
    curr_first, _, curr_missing = curr_range
    expected = prev_last + 1
    if curr_first == expected:
        return None, None
    if curr_first <= prev_last:
        return (
            f"page numbers jump from {prev_last} to {curr_first} (expected {expected}): repeated or out-of-order page?",
            None,
        )
    # Tolerate a single-page gap when either capture has only one page or a missing spread label
    # (e.g. a blank verso facing a chapter start, or an unsplit spread missing one label).
    single_or_missing = (
        prev_missing
        or curr_missing
        or (previous.result is not None and len(previous.result.pages) == 1)
        or (current.result is not None and len(current.result.pages) == 1)
    )
    if curr_first == expected + 1 and single_or_missing:
        return None, f"page {expected} has no detected label (blank facing page or missing page number)"
    return f"page numbers jump from {prev_last} to {curr_first} (expected {expected}): missed page?", None


def sequence_issue(previous: CaptureRecord | None, current: CaptureRecord) -> str | None:
    """Return a flag string if consecutive captures repeat, go backwards, or skip beyond a missing label."""
    issue, _ = sequence_check(previous, current)
    return issue


class Pipeline:
    def __init__(
        self,
        out_dir: Path,
        primary: OcrBackend,
        verifier: OcrBackend | None = None,
        verify_mode: str = "compare",  # "compare": check every page; "escalate": re-read only flagged pages
        workers: int = 2,
        on_result: Callable[[CaptureRecord], None] | None = None,
    ):
        self.verify_mode = verify_mode
        self.out_dir = out_dir
        self.pages_dir = out_dir / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.primary = primary
        self.verifier = verifier
        self.on_result = on_result
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ocr")
        self._lock = threading.Lock()
        self._records: dict[int, CaptureRecord] = {}
        self._pending = 0

    @property
    def pending(self) -> int:
        with self._lock:
            return self._pending

    def records(self) -> list[CaptureRecord]:
        with self._lock:
            return [self._records[i] for i in sorted(self._records)]

    def submit(self, index: int, image: np.ndarray, sharpness: float, low_confidence: bool) -> None:
        record = CaptureRecord(index, self.pages_dir / f"capture_{index:04d}.jpg", sharpness, low_confidence)
        with self._lock:
            self._records[index] = record
            self._pending += 1
        self._pool.submit(self._process, record, image)

    def _process(self, record: CaptureRecord, image: np.ndarray) -> None:
        try:
            cv2.imwrite(str(record.image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            start = time.monotonic()
            record.result = self.primary.read(record.image_path)
            record.ocr_seconds = time.monotonic() - start
            if record.result.rotation_cw:
                cv2.imwrite(str(record.image_path), rotate_cw(image, record.result.rotation_cw), [cv2.IMWRITE_JPEG_QUALITY, 95])
            record.issues += record.result.issues
            if len(record.result.pages) == 2 and len(record.labels) == 1:
                missing_side = next(p.position for p in record.result.pages if p.label is None)
                record.notes.append(f"no printed page number detected on {missing_side} page")
            if self.verifier is not None and self.verify_mode == "compare":
                record.verifier_result = self.verifier.read(record.image_path)
                score = agreement(record.result, record.verifier_result)
                if score < MIN_AGREEMENT:
                    record.issues.append(
                        f"{self.primary.name} and {self.verifier.name} disagree (word similarity {score:.2f})"
                    )
            elif self.verifier is not None and self.verify_mode == "escalate" and record.issues:
                self._escalate(record)
            if record.low_confidence_capture:
                record.issues.append("page never fully settled before capture")
        except Exception as e:  # surfaced as a flag on the page, and printed
            print(f"OCR failed for capture {record.index}: {e}", file=sys.stderr)
            record.issues.append(f"OCR error: {e}")
        newly_flagged = []
        dirty = []
        with self._lock:
            previous = self._records.get(record.index - 1)
            following = self._records.get(record.index + 1)
            for before, after in ((previous, record), (record, following)):
                if before is None or after is None or before.result is None or after.result is None:
                    continue
                problem, note = sequence_check(before, after)
                if note and note not in after.notes:
                    after.notes.append(note)
                    dirty.append(after)
                if problem and problem not in after.issues:
                    after.issues.append(problem)
                    newly_flagged.append(after)
            self._pending -= 1
        # Results arrive out of order, so a neighbour that finished earlier can gain a note or flag now.
        for r in {id(r): r for r in [record, *dirty, *newly_flagged]}.values():
            self._write_record(r)
        for r in {id(r): r for r in [record, *newly_flagged]}.values():
            if self.on_result:
                self.on_result(r)

    def _escalate(self, record: CaptureRecord) -> None:
        assert self.verifier is not None
        original_issues = record.issues
        escalated = self.verifier.read(record.image_path)
        record.verifier_result = escalated
        if escalated.legible:
            record.notes.append(
                f"re-read by {self.verifier.name} because {self.primary.name} reported: {'; '.join(original_issues)}"
            )
            record.result, record.issues = escalated, []
        else:
            record.issues = original_issues + [f"{self.verifier.name} also could not read it: {'; '.join(escalated.issues)}"]

    def _write_record(self, record: CaptureRecord) -> None:
        data = {
            "notes": record.notes,
            "capture": record.index,
            "image": record.image_path.name,
            "sharpness": record.sharpness,
            "engine": self.primary.name,
            "ocr_seconds": round(record.ocr_seconds, 2),
            "issues": record.issues,
            "pages": [vars(p) for p in record.result.pages] if record.result else [],
            "lines": [
                {
                    "text": ln.text,
                    "confidence": round(ln.confidence, 4),
                    "box": {
                        "x0": round(ln.x0, 4),
                        "y0": round(ln.y0, 4),
                        "x1": round(ln.x1, 4),
                        "y1": round(ln.y1, 4),
                    },
                }
                for ln in record.result.lines
            ] if record.result else [],
        }
        record.image_path.with_suffix(".json").write_text(json.dumps(data, indent=2))

    def close(self) -> list[CaptureRecord]:
        self._pool.shutdown(wait=True)
        records = self.records()
        chunks = []
        for r in records:
            if r.result is None:
                continue
            for page in r.result.pages:
                label = f" (printed page {page.label})" if page.label else ""
                chunks.append(f"<!-- capture {r.index} {page.position}{label} -->\n{page.text}")
        (self.out_dir / "book.txt").write_text("\n\n".join(chunks) + "\n")
        flagged = [r for r in records if r.needs_attention]
        (self.out_dir / "flagged.json").write_text(json.dumps(
            [{"capture": r.index, "image": r.image_path.name, "issues": r.issues} for r in flagged], indent=2))
        return records
