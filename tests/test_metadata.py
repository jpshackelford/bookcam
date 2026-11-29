import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading

from pageturn.metadata import (
    BookMetadata,
    extract_isbns,
    extract_metadata_heuristics,
    extract_metadata_with_llm,
    extract_toc,
    extract_year,
)
from pageturn.ocr import Line, OcrResult, PageText
from pageturn.pipeline import CaptureRecord


def _rec(index: int, role: str, text: str, lines: list[Line] | None = None) -> CaptureRecord:
    return CaptureRecord(
        index=index,
        image_path=Path(f"capture_{index:04d}.jpg"),
        sharpness=1000.0,
        low_confidence_capture=False,
        result=OcrResult(pages=[PageText("single", None, text)], lines=lines or []),
        role=role,
    )


def test_isbn_validation_filters_invalid_checksums():
    text = "ISBN-13: 978-0-306-40615-7  ISBN-10: 0-306-40615-2  Bad: 978-0-306-40615-8  Phone: 555-123-4567"
    assert extract_isbns(text) == ["9780306406157", "0306406152"]


def test_heuristics_extract_bibliographic_fields_and_toc():
    records = [
        _rec(1, "front_cover", "MEDIEVAL CHRONICLES\nby Alice Historian"),
        _rec(2, "back_cover", "ISBN 978-0-306-40615-7"),
        _rec(3, "spine", "MEDIEVAL CHRONICLES  OXFORD"),
        _rec(
            4, "title_page", "MEDIEVAL CHRONICLES\nA Documentary Study\nby Alice Historian\nOxford University Press",
            lines=[
                Line("MEDIEVAL CHRONICLES", 1.0, 0.15, 0.18, 0.85, 0.28),
                Line("A Documentary Study", 1.0, 0.22, 0.32, 0.78, 0.36),
                Line("by Alice Historian", 1.0, 0.30, 0.45, 0.70, 0.49),
                Line("Oxford University Press", 1.0, 0.25, 0.80, 0.75, 0.84),
            ],
        ),
        _rec(
            5, "copyright_page",
            "First published in 1994\nCopyright © 1994 by Alice Historian\n"
            "Published by Oxford University Press\nSecond edition\n"
            "Library of Congress Control Number: 94-12345\nISBN 0-306-40615-2",
        ),
        _rec(
            6, "toc",
            "Contents\nPreface .... vii\n1. Origins of the Crisis .... 1\n2. Accounts of the Era ... 42\nIndex 210",
        ),
    ]
    meta = extract_metadata_heuristics(records)
    assert meta.title == "MEDIEVAL CHRONICLES"
    assert meta.subtitle == "A Documentary Study"
    assert meta.authors == ["Alice Historian"]
    assert meta.publisher == "Oxford University Press"
    assert meta.year == 1994
    assert meta.edition == "Second edition"
    assert meta.lccn == "94-12345"
    assert set(meta.isbn) == {"9780306406157", "0306406152"}
    assert [(e.title, e.page) for e in meta.toc] == [
        ("Preface", "vii"),
        ("1. Origins of the Crisis", "1"),
        ("2. Accounts of the Era", "42"),
        ("Index", "210"),
    ]
    header = meta.format_header()
    assert "title: MEDIEVAL CHRONICLES" in header and "year: 1994" in header
    assert BookMetadata.from_dict(meta.to_dict()) == meta


def test_extract_metadata_with_local_llm():
    payload = {
        "title": "The Chronicle",
        "subtitle": "Annotated Edition",
        "authors": ["Alice Historian", "Bob Editor"],
        "publisher": "Cambridge University Press",
        "year": 2001,
        "isbn": ["978-0-306-40615-7"],
        "edition": "Revised edition",
        "lccn": "2001-9988",
        "toc": [{"title": "Introduction", "page": "1"}],
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        meta = extract_metadata_with_llm(
            [_rec(1, "title_page", "The Chronicle"), _rec(2, "copyright_page", "2001")],
            model="test-local",
            base_url=f"http://127.0.0.1:{port}/v1",
        )
    finally:
        server.shutdown()
    assert meta.title == "The Chronicle"
    assert meta.authors == ["Alice Historian", "Bob Editor"]
    assert meta.year == 2001
    assert meta.isbn == ["9780306406157"]
    assert meta.extraction_method == "llm:test-local"


def test_extract_toc_ignores_trailing_historical_years():
    from pageturn.metadata import extract_toc

    sample = (
        "98. The ordinance of labourers, 18 June 1349\n"
        "99. The statute of labourers, 1351\n"
        "100. Introduction ... 12\n"
        "101. Plague in Florence 24\n"
    )
    entries = extract_toc(sample)
    assert [(e.title, e.page) for e in entries] == [
        ("100. Introduction", "12"),
        ("101. Plague in Florence", "24"),
    ]
