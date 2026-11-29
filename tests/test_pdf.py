import base64
import re
import zlib
import cv2
import numpy as np

from pageturn.metadata import BookMetadata
from pageturn.ocr import Line, OcrResult, PageText
from pageturn.pdf import build_pdf, build_pdf_from_scan
from pageturn.pipeline import CaptureRecord, Pipeline
from stubs import StubOcr


def _pdf_text_content(pdf_bytes: bytes) -> str:
    """Decompress FlateDecode (and ASCII85+FlateDecode) streams in a ReportLab PDF."""
    parts = [pdf_bytes.decode("latin-1", "ignore")]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", pdf_bytes, re.DOTALL):
        raw = m.group(1)
        candidates = [raw]
        if raw.rstrip().endswith(b"~>"):
            try:
                candidates.append(base64.a85decode(raw, adobe=True))
            except ValueError:
                pass
        for data in candidates:
            try:
                parts.append(zlib.decompress(data).decode("latin-1", "ignore"))
                break
            except zlib.error:
                pass
    return "\n".join(parts)


def test_build_pdf_splits_spreads_orders_covers_and_embeds_searchable_text(tmp_path):
    img = np.full((600, 800, 3), 240, np.uint8)
    recs = []
    specs = [
        (1, "front_cover", OcrResult(pages=[PageText("single", None, "Front Cover Title")], lines=[Line("Front Cover Title", 1.0, 0.2, 0.2, 0.8, 0.3)])),
        (2, "back_cover", OcrResult(pages=[PageText("single", None, "Back Cover Blurb")], lines=[Line("Back Cover Blurb", 1.0, 0.2, 0.3, 0.8, 0.4)])),
        (3, "body", OcrResult(
            pages=[PageText("left", "10", "Left page unique word alpha"), PageText("right", "11", "Right page unique word beta")],
            lines=[
                Line("10", 1.0, 0.08, 0.05, 0.12, 0.08),
                Line("Left page unique word alpha", 1.0, 0.08, 0.20, 0.44, 0.24),
                Line("Left line two", 1.0, 0.08, 0.30, 0.44, 0.34),
                Line("Left line three", 1.0, 0.08, 0.40, 0.44, 0.44),
                Line("11", 1.0, 0.88, 0.05, 0.92, 0.08),
                Line("Right page unique word beta", 1.0, 0.56, 0.20, 0.92, 0.24),
                Line("Right line two", 1.0, 0.56, 0.30, 0.92, 0.34),
                Line("Right line three", 1.0, 0.56, 0.40, 0.92, 0.44),
            ],
        )),
    ]
    for idx, role, res in specs:
        p = tmp_path / f"capture_{idx:04d}.jpg"
        cv2.imwrite(str(p), img)
        recs.append(CaptureRecord(idx, p, 1000.0, False, result=res, role=role))

    meta = BookMetadata(title="Sample Book", authors=["Jane Doe"], year=2024, isbn=["9780306406157"])

    # Page layout: front_cover (1) + split body spread (2) + back_cover at end (1) = 4 pages
    pdf_page = build_pdf(recs, tmp_path / "page.pdf", metadata=meta, layout="page")
    raw_page = pdf_page.read_bytes()
    assert raw_page.startswith(b"%PDF-")
    assert raw_page.count(b"/Type /Page\n") == 4
    content = _pdf_text_content(raw_page)
    assert "Front Cover Title" in content
    assert "Left page unique word alpha" in content
    assert "Right page unique word beta" in content
    assert "Back Cover Blurb" in content
    # Back cover must appear AFTER body pages in page layout
    assert content.index("Front Cover Title") < content.index("Left page unique word alpha") < content.index("Back Cover Blurb")
    assert "Sample Book" in content

    # Spread layout: 3 captures = 3 pages
    pdf_spread = build_pdf(recs, tmp_path / "spread.pdf", metadata=meta, layout="spread")
    assert pdf_spread.read_bytes().count(b"/Type /Page\n") == 3


def test_build_pdf_from_existing_scan_directory(tmp_path):
    res = OcrResult(
        pages=[PageText("single", "1", "searchable phrase from disk")],
        lines=[Line("searchable phrase from disk", 1.0, 0.1, 0.2, 0.8, 0.25)],
    )
    pipe = Pipeline(tmp_path, StubOcr("stub", {1: res}), workers=1, pdf_layout=None)
    pipe.submit(1, np.full((120, 160, 3), 230, np.uint8), sharpness=500.0, low_confidence=False)
    pipe.close()
    assert not (tmp_path / "book.pdf").exists()

    rebuilt = build_pdf_from_scan(tmp_path, layout="page")
    assert rebuilt.exists()
    assert "searchable phrase from disk" in _pdf_text_content(rebuilt.read_bytes())
