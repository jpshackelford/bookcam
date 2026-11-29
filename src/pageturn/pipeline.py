"""Background OCR, verification, book metadata, PDF export, and output writing."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np

from .metadata import (
    BookMetadata,
    COVER_ROLES,
    FRONTMATTER_ROLES,
    extract_metadata_heuristics,
    extract_metadata_with_llm,
)
from .metrics import rotate_cw
from .ocr import Line, OcrBackend, OcrResult, PageText
from .pdf import build_pdf

MIN_AGREEMENT = 0.96  # below this word-level similarity, two engines are flagged as disagreeing
REFINE_MIN_AGREEMENT = 0.94  # below this in refine mode, escalate to the stronger model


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
    role: str = "body"

    @property
    def needs_attention(self) -> bool:
        return bool(self.issues)

    @property
    def labels(self) -> list[int]:
        if self.result is None:
            return []
        out: list[int] = []
        for p in self.result.pages:
            if p.label is not None:
                s = str(p.label).strip()
                if s.isdigit():
                    out.append(int(s))
        return out

    @property
    def all_labels(self) -> list[str]:
        if self.result is None:
            return []
        return [str(p.label).strip() for p in self.result.pages if p.label is not None and str(p.label).strip()]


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
    if previous is None or previous.role != "body" or current.role != "body":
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
        verify_mode: str = "compare",  # "compare", "escalate", or "refine" (primary + verifier + optional escalator)
        workers: int = 2,
        on_result: Callable[[CaptureRecord], None] | None = None,
        pdf_layout: str | None = "page",
        metadata_llm: tuple[str, str | None, str] | None = None,
        escalator: OcrBackend | None = None,
        library=None,
    ):
        self.verify_mode = verify_mode
        self.out_dir = out_dir
        self.pages_dir = out_dir / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.primary = primary
        self.verifier = verifier
        self.escalator = escalator
        self.library = library
        self.book_id: int | None = None
        self.checklist_state: dict[str, str] = {}
        self.on_result = on_result
        self.pdf_layout = pdf_layout
        self.metadata_llm = metadata_llm
        self.metadata: BookMetadata | None = None
        self.pdf_path: Path | None = None
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ocr")
        self._lock = threading.Lock()
        self._records: dict[int, CaptureRecord] = {}
        self._queued = 0
        self._processed = 0
        self._pending = 0

    @property
    def queued(self) -> int:
        with self._lock:
            return self._queued

    @property
    def processed(self) -> int:
        with self._lock:
            return self._processed

    @property
    def pending(self) -> int:
        with self._lock:
            return self._pending

    @property
    def flagged_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._records.values() if r.needs_attention)

    def records(self) -> list[CaptureRecord]:
        with self._lock:
            return [self._records[i] for i in sorted(self._records)]

    def submit(
        self,
        index: int,
        image: np.ndarray,
        sharpness: float,
        low_confidence: bool,
        role: str = "body",
    ) -> None:
        record = CaptureRecord(
            index, self.pages_dir / f"capture_{index:04d}.jpg", sharpness, low_confidence, role=role
        )
        with self._lock:
            self._records[index] = record
            self._queued += 1
            self._pending += 1
        self._pool.submit(self._process, record, image)

    def _process(self, record: CaptureRecord, image: np.ndarray) -> None:
        try:
            cv2.imwrite(str(record.image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            start = time.monotonic()
            record.result = self.primary.read(record.image_path)
            record.ocr_seconds = time.monotonic() - start
            if record.result.rotation_cw:
                cv2.imwrite(
                    str(record.image_path),
                    rotate_cw(image, record.result.rotation_cw),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
            for iss in record.result.issues:
                if record.role in COVER_ROLES and ("no text found" in iss or "edge" in iss):
                    record.notes.append(f"{record.role}: {iss}")
                else:
                    record.issues.append(iss)
            if record.role == "body" and len(record.result.pages) == 2 and len(record.labels) == 1:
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
            elif self.verifier is not None and self.verify_mode == "refine":
                self._refine(record)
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
            self._processed += 1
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
        primary_lines = record.result.lines if record.result else []
        escalated = self.verifier.read(record.image_path)
        record.verifier_result = escalated
        if escalated.legible:
            if not escalated.lines and primary_lines:
                escalated = OcrResult(
                    pages=escalated.pages, legible=True, issues=[], lines=primary_lines,
                    rotation_cw=escalated.rotation_cw,
                )
            record.notes.append(
                f"re-read by {self.verifier.name} because {self.primary.name} reported: {'; '.join(original_issues)}"
            )
            record.result, record.issues = escalated, []
        else:
            record.issues = original_issues + [f"{self.verifier.name} also could not read it: {'; '.join(escalated.issues)}"]

    def _refine(self, record: CaptureRecord) -> None:
        """Use verifier (e.g. Gemini Flash-Lite) as primary text, keeping Vision lines; escalate problems."""
        assert self.verifier is not None and record.result is not None
        primary_res = record.result
        primary_lines = primary_res.lines
        refined, used_patch = _read_or_proofread(self.verifier, record.image_path, primary_res)
        if used_patch:
            record.notes.append(f"proofread-patch fallback by {self.verifier.name} (recitation filter)")
        record.verifier_result = refined
        score = agreement(primary_res, refined)
        # Covers/spines often have stylized fonts that Vision mangles while Flash-Lite reads cleanly;
        # only escalate covers if Flash-Lite itself reports illegibility.
        needs_escalation = (
            not refined.legible
            or (record.role not in COVER_ROLES and (score < REFINE_MIN_AGREEMENT or bool(record.issues)))
        )
        if not needs_escalation:
            record.result = OcrResult(
                pages=refined.pages,
                legible=True,
                issues=[],
                lines=refined.lines or primary_lines,
                rotation_cw=primary_res.rotation_cw,
            )
            record.notes.append(f"refined by {self.verifier.name} (agreement {score:.3f})")
            return

        if self.escalator is not None:
            esc, esc_patch = _read_or_proofread(self.escalator, record.image_path, primary_res)
            if esc_patch:
                record.notes.append(f"proofread-patch fallback by {self.escalator.name} (recitation filter)")
            if esc.legible:
                record.result = OcrResult(
                    pages=esc.pages,
                    legible=True,
                    issues=[],
                    lines=esc.lines or primary_lines,
                    rotation_cw=primary_res.rotation_cw,
                )
                record.issues = []
                record.notes.append(
                    f"escalated to {self.escalator.name} ({self.primary.name}/{self.verifier.name} agreement {score:.3f})"
                )
                return
            record.issues = list(record.issues) + [
                f"{self.escalator.name} marked page illegible (re-scan?): {'; '.join(esc.issues) or 'unreadable'}"
            ]
            return

        # No escalator configured: keep refined text if legible, but flag low agreement or illegibility.
        if refined.legible:
            record.result = OcrResult(
                pages=refined.pages,
                legible=True,
                issues=[],
                lines=refined.lines or primary_lines,
                rotation_cw=primary_res.rotation_cw,
            )
        if score < REFINE_MIN_AGREEMENT:
            record.issues.append(
                f"{self.primary.name} and {self.verifier.name} disagree (word similarity {score:.2f})"
            )
        elif not refined.legible:
            record.issues.extend(refined.issues or [f"{self.verifier.name} marked page illegible"])

    def reclassify_role(self, index: int, new_role: str) -> None:
        """Update a capture's role (e.g. when end-of-TOC promotes a capture to 'body') and rewrite its JSON."""
        with self._lock:
            rec = self._records.get(index)
            if rec is None or rec.role == new_role:
                return
            rec.role = new_role
            rec.notes.append(f"role updated to {new_role}")
        self._write_record(rec)

    def _write_record(self, record: CaptureRecord) -> None:
        data = {
            "notes": record.notes,
            "capture": record.index,
            "role": record.role,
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

    def _extract_metadata(self, records: list[CaptureRecord]) -> BookMetadata | None:
        if not any(r.role in FRONTMATTER_ROLES for r in records):
            return None
        if self.metadata_llm is not None:
            model, base_url, api_key = self.metadata_llm
            try:
                return extract_metadata_with_llm(records, model, base_url, api_key)
            except Exception as e:
                print(f"LLM metadata extraction failed ({e}); falling back to local heuristics.", file=sys.stderr)
        return extract_metadata_heuristics(records)

    def close(self) -> list[CaptureRecord]:
        self._pool.shutdown(wait=True)
        records = self.records()
        self.metadata = self._extract_metadata(records)
        if self.metadata is not None:
            (self.out_dir / "metadata.json").write_text(json.dumps(self.metadata.to_dict(), indent=2))

        chunks = []
        if self.metadata is not None:
            chunks.append(self.metadata.format_header())
        for r in records:
            if r.result is None:
                continue
            role_tag = "" if r.role == "body" else f" {r.role}"
            for page in r.result.pages:
                label = f" (printed page {page.label})" if page.label else ""
                chunks.append(f"<!-- capture {r.index}{role_tag} {page.position}{label} -->\n{page.text}")
        (self.out_dir / "book.txt").write_text("\n\n".join(chunks) + "\n")

        flagged = [r for r in records if r.needs_attention]
        (self.out_dir / "flagged.json").write_text(json.dumps(
            [{"capture": r.index, "role": r.role, "image": r.image_path.name, "issues": r.issues} for r in flagged],
            indent=2,
        ))

        if self.pdf_layout and any(r.image_path.exists() for r in records):
            self.pdf_path = build_pdf(
                records,
                self.out_dir / "book.pdf",
                metadata=self.metadata,
                layout=self.pdf_layout,
            )
        if self.library is not None and records:
            from .library import make_fingerprint

            fp_texts = [
                r.result.full_text
                for r in records
                if r.role in FRONTMATTER_ROLES and r.result is not None and r.result.full_text.strip()
            ]
            fp = make_fingerprint(fp_texts) if fp_texts else ""
            if self.book_id is None:
                self.book_id = self.library.create_book(
                    scan_dir=self.out_dir,
                    metadata=self.metadata,
                    checklist=self.checklist_state,
                    fingerprint=fp,
                )
            else:
                self.library.update_book(
                    self.book_id,
                    metadata=self.metadata,
                    checklist=self.checklist_state,
                    fingerprint=fp,
                    scan_dir=self.out_dir,
                )
            for r in records:
                lbls = r.all_labels
                self.library.record_capture(self.book_id, r.index, r.role, lbls, r.image_path.name, scan_dir=self.out_dir)
        return records


def _read_or_proofread(
    backend: OcrBackend,
    image_path: Path,
    primary_res: OcrResult,
) -> tuple[OcrResult, bool]:
    """Call backend.read(), falling back to backend.proofread() if a recitation filter blocks full transcription."""
    from .ocr.llm import RecitationBlockedError

    try:
        return backend.read(image_path), False
    except RecitationBlockedError:
        proofread = getattr(backend, "proofread", None)
        if proofread is None:
            raise
        return proofread(image_path, primary_res), True


def refine_scan(
    scan_dir: Path,
    verifier: OcrBackend,
    escalator: OcrBackend | None = None,
    workers: int = 4,
    pdf_layout: str | None = "page",
) -> tuple[list[CaptureRecord], dict[str, int]]:
    """Refine an existing scan folder using verifier (e.g. Flash-Lite) + selective escalator (e.g. Flash).

    Preserves Apple Vision's per-line bounding boxes for PDF text alignment and gutter splitting.
    """
    pages_dir = scan_dir / "pages"
    json_paths = sorted(pages_dir.glob("capture_*.json"))
    if not json_paths:
        raise FileNotFoundError(f"No capture_*.json files in {pages_dir}")

    records: list[CaptureRecord] = []
    for jp in json_paths:
        data = json.loads(jp.read_text())
        pages = [PageText(p["position"], p.get("label"), p.get("text", "")) for p in data.get("pages", [])]
        lines = [
            Line(
                text=ln["text"],
                confidence=float(ln.get("confidence", 1.0)),
                x0=float(ln["box"]["x0"]),
                y0=float(ln["box"]["y0"]),
                x1=float(ln["box"]["x1"]),
                y1=float(ln["box"]["y1"]),
            )
            for ln in data.get("lines", [])
        ]
        res = OcrResult(pages=pages, legible=not data.get("issues"), issues=list(data.get("issues", [])), lines=lines)
        records.append(CaptureRecord(
            index=int(data["capture"]),
            image_path=pages_dir / data["image"],
            sharpness=float(data.get("sharpness", 0.0)),
            low_confidence_capture=False,
            result=res,
            issues=list(data.get("issues", [])),
            notes=list(data.get("notes", [])),
            ocr_seconds=float(data.get("ocr_seconds", 0.0)),
            role=data.get("role", "body"),
        ))

    stats = {"total": len(records), "refined": 0, "escalated": 0, "flagged": 0}
    lock = threading.Lock()

    def _one(rec: CaptureRecord) -> None:
        if rec.result is None or not rec.image_path.exists():
            return
        primary_res = rec.result
        primary_lines = primary_res.lines
        # Clear stale backend errors from any prior failed run before re-evaluating.
        prior_issues = [i for i in rec.issues if not i.startswith("OCR error:")]
        rec.issues = prior_issues
        try:
            refined, used_patch = _read_or_proofread(verifier, rec.image_path, primary_res)
            if used_patch:
                rec.notes.append(f"proofread-patch fallback by {verifier.name} (recitation filter)")
            score = agreement(primary_res, refined)
            needs_esc = (
                not refined.legible
                or (rec.role not in COVER_ROLES and (score < REFINE_MIN_AGREEMENT or bool(prior_issues)))
            )
            if not needs_esc:
                rec.result = OcrResult(pages=refined.pages, legible=True, issues=[], lines=refined.lines or primary_lines)
                rec.issues = []
                rec.notes.append(f"refined by {verifier.name} (agreement {score:.3f})")
                with lock:
                    stats["refined"] += 1
            elif escalator is not None:
                esc, esc_patch = _read_or_proofread(escalator, rec.image_path, primary_res)
                if esc_patch:
                    rec.notes.append(f"proofread-patch fallback by {escalator.name} (recitation filter)")
                with lock:
                    stats["escalated"] += 1
                if esc.legible:
                    rec.result = OcrResult(pages=esc.pages, legible=True, issues=[], lines=esc.lines or primary_lines)
                    rec.issues = []
                    rec.notes.append(f"escalated to {escalator.name} (agreement {score:.3f})")
                else:
                    rec.issues = list(prior_issues) + [
                        f"{escalator.name} marked page illegible (re-scan?): {'; '.join(esc.issues) or 'unreadable'}"
                    ]
                    with lock:
                        stats["flagged"] += 1
            else:
                if refined.legible:
                    rec.result = OcrResult(pages=refined.pages, legible=True, issues=[], lines=refined.lines or primary_lines)
                if rec.role not in COVER_ROLES and score < REFINE_MIN_AGREEMENT:
                    rec.issues.append(f"primary and {verifier.name} disagree (word similarity {score:.2f})")
                elif not refined.legible:
                    rec.issues.extend(refined.issues or [f"{verifier.name} marked page illegible"])
                with lock:
                    stats["flagged"] += 1
        except Exception as e:
            print(f"Refine failed for capture {rec.index}: {e}", file=sys.stderr)
            rec.issues = list(prior_issues) + [f"OCR error: {e}"]
            with lock:
                stats["flagged"] += 1

        data = {
            "notes": rec.notes,
            "capture": rec.index,
            "role": rec.role,
            "image": rec.image_path.name,
            "sharpness": rec.sharpness,
            "engine": verifier.name,
            "ocr_seconds": round(rec.ocr_seconds, 2),
            "issues": rec.issues,
            "pages": [vars(p) for p in rec.result.pages],
            "lines": [
                {
                    "text": ln.text,
                    "confidence": round(ln.confidence, 4),
                    "box": {"x0": round(ln.x0, 4), "y0": round(ln.y0, 4), "x1": round(ln.x1, 4), "y1": round(ln.y1, 4)},
                }
                for ln in rec.result.lines
            ],
        }
        rec.image_path.with_suffix(".json").write_text(json.dumps(data, indent=2))

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="refine") as pool:
        list(pool.map(_one, records))

    # Re-run sequence check on refined body pages
    for prev, curr in zip(records, records[1:]):
        problem, note = sequence_check(prev, curr)
        if note and note not in curr.notes:
            curr.notes.append(note)
        if problem and problem not in curr.issues:
            curr.issues.append(problem)

    meta_path = scan_dir / "metadata.json"
    if any(r.role in FRONTMATTER_ROLES for r in records):
        metadata = extract_metadata_heuristics(records)
        if hasattr(verifier, "model") and hasattr(verifier, "client"):
            try:
                metadata = extract_metadata_with_llm(
                    records,
                    verifier.model,
                    str(verifier.client.base_url) if verifier.client.base_url else None,
                    verifier.client.api_key or "local",
                )
            except Exception as e:
                print(f"LLM metadata refresh failed ({e}); using refined heuristics.", file=sys.stderr)
        meta_path.write_text(json.dumps(metadata.to_dict(), indent=2))
    else:
        metadata = BookMetadata.from_dict(json.loads(meta_path.read_text())) if meta_path.exists() else None

    chunks = []
    if metadata is not None:
        chunks.append(metadata.format_header())
    for r in records:
        if r.result is None:
            continue
        role_tag = "" if r.role == "body" else f" {r.role}"
        for page in r.result.pages:
            label = f" (printed page {page.label})" if page.label else ""
            chunks.append(f"<!-- capture {r.index}{role_tag} {page.position}{label} -->\n{page.text}")
    (scan_dir / "book.txt").write_text("\n\n".join(chunks) + "\n")

    flagged = [r for r in records if r.needs_attention]
    stats["flagged"] = len(flagged)
    (scan_dir / "flagged.json").write_text(json.dumps(
        [{"capture": r.index, "role": r.role, "image": r.image_path.name, "issues": r.issues} for r in flagged],
        indent=2,
    ))

    if pdf_layout and any(r.image_path.exists() for r in records):
        build_pdf(records, scan_dir / "book.pdf", metadata=metadata, layout=pdf_layout)

    # Sync improved metadata back into library.sqlite if this scan belongs to a tracked book.
    lib_path = scan_dir.parent / "library.sqlite"
    if metadata is not None and lib_path.exists():
        from .library import BookLibrary

        lib = BookLibrary(lib_path)
        try:
            target_id = None
            for b in lib.list_books():
                if Path(b.scan_dir).resolve() == scan_dir.resolve():
                    target_id = b.id
                    break
            if target_id is None:
                fm_text = "\n".join(
                    r.result.full_text for r in records if r.role in FRONTMATTER_ROLES and r.result is not None
                )
                found = lib.identify_book(fm_text) if fm_text.strip() else None
                if found is not None:
                    target_id = found[0].id
            if target_id is not None:
                lib.update_book(target_id, metadata=metadata)
        finally:
            lib.close()

    return records, stats
