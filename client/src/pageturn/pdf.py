"""Build searchable PDFs (page images + invisible aligned OCR text layer + bookmarks)."""

from __future__ import annotations

import io
import json
import unicodedata
from pathlib import Path
from typing import Any

import cv2
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas as rl_canvas

from .metadata import BookMetadata
from .ocr.base import Line, OcrResult, PageText
from .ocr.layout import find_gutter_line


# Standard book order for PDF assembly when frontmatter/covers were captured.
_ROLE_ORDER = {
    "front_cover": 0,
    "title_page": 1,
    "copyright_page": 2,
    "toc": 3,
    "body": 4,
    "back_cover": 5,
    "spine": 6,
}

_SINGLE_IMAGE_ROLES = {"front_cover", "back_cover", "spine", "title_page", "copyright_page"}


_PUNCT_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})


def _pdf_safe_text(text: str) -> str:
    """Ensure text renders cleanly in PDF Type-1 Helvetica while preserving ASCII punctuation."""
    normalized = unicodedata.normalize("NFKC", text).translate(_PUNCT_MAP)
    return normalized.encode("latin-1", "ignore").decode("latin-1")


def _page_size_pt(img_w: int, img_h: int, max_dim_pt: float = 792.0) -> tuple[float, float]:
    scale = max_dim_pt / max(img_w, img_h, 1)
    return img_w * scale, img_h * scale


def _draw_jpeg_and_ocr(
    c: rl_canvas.Canvas,
    bgr_img,
    lines: list[Line],
    fallback_text: str,
    jpeg_quality: int = 85,
) -> tuple[float, float]:
    h, w = bgr_img.shape[:2]
    page_w, page_h = _page_size_pt(w, h)
    c.setPageSize((page_w, page_h))

    ok, buf = cv2.imencode(".jpg", bgr_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if ok:
        c.drawImage(ImageReader(io.BytesIO(buf.tobytes())), 0, 0, width=page_w, height=page_h)

    if lines:
        for ln in sorted(lines, key=lambda item: (item.y0, item.x0)):
            text = _pdf_safe_text(ln.text.strip())
            if not text:
                continue
            x0 = max(0.0, min(1.0, ln.x0))
            x1 = max(x0, min(1.0, ln.x1))
            y0 = max(0.0, min(1.0, ln.y0))
            y1 = max(y0, min(1.0, ln.y1))
            box_w = max(2.0, (x1 - x0) * page_w)
            box_h = max(4.0, (y1 - y0) * page_h)
            font_size = min(max(6.0, box_h * 0.72), 36.0)
            natural_w = stringWidth(text, "Helvetica", font_size)
            horiz_scale = 100.0 if natural_w <= 0 else max(30.0, min(250.0, 100.0 * box_w / natural_w))

            tx = c.beginText(x0 * page_w, (1.0 - y1) * page_h + 0.15 * box_h)
            tx.setTextRenderMode(3)  # invisible, selectable & searchable
            tx.setFont("Helvetica", font_size)
            tx.setHorizScale(horiz_scale)
            tx.textOut(text + " ")
            c.drawText(tx)
    elif fallback_text.strip():
        # Fallback for backends without per-line boxes (e.g. LLM OCR): place invisible text top-to-bottom.
        raw_lines = [s.strip() for s in fallback_text.splitlines() if s.strip()]
        if raw_lines:
            margin_x = 0.05 * page_w
            step_y = min(14.0, (0.90 * page_h) / max(len(raw_lines), 1))
            font_size = max(6.0, min(11.0, step_y * 0.8))
            y = 0.95 * page_h
            for s in raw_lines:
                safe = _pdf_safe_text(s)
                tx = c.beginText(margin_x, y)
                tx.setTextRenderMode(3)
                tx.setFont("Helvetica", font_size)
                tx.textOut(safe)
                c.drawText(tx)
                y -= step_y
                if y < 12.0:
                    break
    return page_w, page_h


def _split_lines_for_crop(lines: list[Line], x_lo: float, x_hi: float, gutter: float, slope: float, is_left: bool) -> list[Line]:
    span = max(1e-6, x_hi - x_lo)
    out: list[Line] = []
    for ln in lines:
        xc = 0.5 * (ln.x0 + ln.x1)
        yc = 0.5 * (ln.y0 + ln.y1)
        side_left = (xc - slope * (yc - 0.5)) < gutter
        if side_left != is_left:
            continue
        out.append(Line(
            text=ln.text,
            confidence=ln.confidence,
            x0=(ln.x0 - x_lo) / span,
            y0=ln.y0,
            x1=(ln.x1 - x_lo) / span,
            y1=ln.y1,
        ))
    return out


def build_pdf(
    records: list[Any],
    out_path: Path,
    metadata: BookMetadata | None = None,
    layout: str = "page",
    jpeg_quality: int = 85,
) -> Path:
    """Create a searchable PDF from CaptureRecords (layout='page' splits spreads; 'spread' keeps full frames)."""
    if layout not in ("page", "spread"):
        raise ValueError(f"Unsupported PDF layout: {layout!r} (expected 'page' or 'spread')")

    ordered = sorted(
        records,
        key=lambda r: (_ROLE_ORDER.get(getattr(r, "role", "body"), 4), r.index),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = rl_canvas.Canvas(str(out_path))
    if metadata is not None:
        if metadata.title:
            c.setTitle(_pdf_safe_text(metadata.title))
        if metadata.authors:
            c.setAuthor(_pdf_safe_text(", ".join(metadata.authors)))
        subject_parts = []
        if metadata.publisher:
            subject_parts.append(metadata.publisher)
        if metadata.year:
            subject_parts.append(str(metadata.year))
        if metadata.isbn:
            subject_parts.append(f"ISBN {', '.join(metadata.isbn)}")
        if subject_parts:
            c.setSubject(_pdf_safe_text(" | ".join(subject_parts)))
    c.setCreator("pageturn")

    page_num = 0
    seen_roles: set[str] = set()

    def _bookmark(title: str) -> None:
        key = f"p_{page_num}"
        c.bookmarkPage(key)
        c.addOutlineEntry(_pdf_safe_text(title), key, level=0, closed=False)

    for rec in ordered:
        if not rec.image_path.exists():
            continue
        img = cv2.imread(str(rec.image_path))
        if img is None:
            continue
        role = getattr(rec, "role", "body")
        res: OcrResult | None = rec.result
        lines = res.lines if res else []
        pages = res.pages if res else []
        found = find_gutter_line(lines) if (layout == "page" and role not in _SINGLE_IMAGE_ROLES and lines) else None
        can_split = (
            layout == "page"
            and role not in _SINGLE_IMAGE_ROLES
            and (len(pages) == 2 or found is not None)
        )

        if can_split:
            gutter, slope = found if found is not None else (0.5, 0.0)
            h, w = img.shape[:2]
            pad = 0.005
            left_x1 = min(1.0, max(0.2, gutter + pad))
            right_x0 = max(0.0, min(0.8, gutter - pad))
            left_pg = pages[0] if len(pages) == 2 else PageText("left", None, "")
            right_pg = pages[1] if len(pages) == 2 else PageText("right", None, "")
            crops = [
                (0.0, left_x1, True, left_pg),
                (right_x0, 1.0, False, right_pg),
            ]
            for x_lo, x_hi, is_left, pg in crops:
                sub_img = img[:, int(x_lo * w) : max(int(x_lo * w) + 1, int(x_hi * w))]
                sub_lines = _split_lines_for_crop(lines, x_lo, x_hi, gutter, slope, is_left)
                _draw_jpeg_and_ocr(c, sub_img, sub_lines, pg.text, jpeg_quality=jpeg_quality)
                page_num += 1
                if role != "body" and role not in seen_roles:
                    _bookmark(role.replace("_", " ").title())
                    seen_roles.add(role)
                elif pg.label:
                    _bookmark(f"Page {pg.label}")
                c.showPage()
        else:
            fallback = res.full_text if res else ""
            _draw_jpeg_and_ocr(c, img, lines, fallback, jpeg_quality=jpeg_quality)
            page_num += 1
            if role != "body" and role not in seen_roles:
                _bookmark(role.replace("_", " ").title())
                seen_roles.add(role)
            elif len(pages) == 1 and pages[0].label:
                _bookmark(f"Page {pages[0].label}")
            elif len(pages) == 2 and any(p.label for p in pages):
                lbls = "-".join(p.label for p in pages if p.label)
                _bookmark(f"Pages {lbls}")
            c.showPage()

    if page_num == 0:
        # Ensure a valid empty PDF if no images existed.
        c.showPage()
    c.save()
    return out_path


def build_pdf_from_scan(scan_dir: Path, out_path: Path | None = None, layout: str = "page") -> Path:
    """Build (or rebuild) a searchable PDF from an existing scan directory's pages/*.json + metadata.json."""
    from .pipeline import CaptureRecord

    pages_dir = scan_dir / "pages"
    records: list[CaptureRecord] = []
    for json_path in sorted(pages_dir.glob("capture_*.json")):
        data = json.loads(json_path.read_text())
        img_path = pages_dir / data["image"]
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
            image_path=img_path,
            sharpness=float(data.get("sharpness", 0.0)),
            low_confidence_capture=False,
            result=res,
            issues=list(data.get("issues", [])),
            notes=list(data.get("notes", [])),
            ocr_seconds=float(data.get("ocr_seconds", 0.0)),
            role=data.get("role", "body"),
        ))

    meta_path = scan_dir / "metadata.json"
    metadata = BookMetadata.from_dict(json.loads(meta_path.read_text())) if meta_path.exists() else None
    return build_pdf(records, out_path or (scan_dir / "book.pdf"), metadata=metadata, layout=layout)
