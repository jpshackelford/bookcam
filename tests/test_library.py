import numpy as np

from pageturn.library import BookLibrary, make_fingerprint
from pageturn.metadata import BookMetadata, is_end_of_toc
from pageturn.ocr import Line, OcrResult, PageText
from pageturn.ui import Status, render


def test_library_tracks_and_identifies_books_by_isbn_title_and_fingerprint(tmp_path):
    lib = BookLibrary(tmp_path / "library.sqlite")
    meta = BookMetadata(
        title="The Medieval Plague Chronicles",
        authors=["Jane Historian"],
        publisher="Oxford University Press",
        year=1994,
        isbn=["9780306406157"],
    )
    fp = make_fingerprint(["The Medieval Plague Chronicles Jane Historian fourteenth century pestilence sources"])
    book_id = lib.create_book(
        scan_dir=tmp_path / "scan1",
        metadata=meta,
        checklist={
            "front_cover": "done",
            "back_cover": "done",
            "spine": "done",
            "title_page": "done",
            "copyright_page": "done",
            "toc": "done",
        },
        fingerprint=fp,
    )
    lib.record_capture(book_id, 1, "front_cover", [], "capture_0001.jpg")
    lib.record_capture(book_id, 2, "body", ["10", "11"], "capture_0002.jpg")

    # 1. Exact ISBN match
    match = lib.identify_book("Random copyright text ISBN 978-0-306-40615-7 printed in UK")
    assert match is not None and match[0].id == book_id and match[1] == "isbn"
    assert match[0].body_captures == 1 and match[0].missing_roles == []

    # 2. Title match without ISBN
    match2 = lib.identify_book("THE MEDIEVAL PLAGUE CHRONICLES\nEdited by Jane Historian")
    assert match2 is not None and match2[0].id == book_id and match2[1] == "title"

    # 3. Unrelated book does not match
    assert lib.identify_book("Introduction to Quantum Mechanics\nDavid Griffiths") is None

    # 4. Update merges new ISBNs and preserves completed checklist entries
    lib.update_book(book_id, metadata=BookMetadata(isbn=["0198534531"]), checklist={"front_cover": "skipped"})
    updated = lib.get_book(book_id)
    assert updated is not None
    assert updated.checklist["front_cover"] == "done"
    assert set(updated.isbn) == {"9780306406157", "0198534531"}
    lib.close()


def test_is_end_of_toc_handles_multipage_toc_and_detects_body_start():
    toc_page_1 = OcrResult(pages=[PageText("single", "v", (
        "Contents\n"
        "Preface vii\n"
        "1. Origins of the Crisis 1\n"
        "2. Accounts from the Chroniclers 24\n"
        "3. Medical Explanations 62\n"
    ))])
    toc_page_2 = OcrResult(pages=[PageText("single", "vi", (
        "4. Civic Ordinances and Quarantine 98\n"
        "5. Economic Consequences 134\n"
        "6. Religious Responses 172\n"
        "Bibliography 210\n"
        "Index 224\n"
    ))])
    chapter_1_body = OcrResult(pages=[PageText("single", "1", (
        "Chapter 1\n"
        "The arrival of the pestilence in the autumn of 1347 transformed every parish in the realm.\n"
        "Contemporary chroniclers recorded with astonishment how rapidly the contagion spread inland.\n"
        "Merchants returning from Mediterranean ports brought stories of whole towns emptied in weeks.\n"
        "Local magistrates scrambled to draft ordinances regulating markets, burials, and travel.\n"
        "Yet neither medical treatises nor municipal statutes seemed capable of halting its advance.\n"
        "By the following spring the mortality had reached even the most remote agricultural valleys.\n"
    ))])

    # Never end TOC before at least one TOC page has been seen
    assert not is_end_of_toc(chapter_1_body, toc_pages_seen=0)
    # Multi-page TOC continues cleanly
    assert not is_end_of_toc(toc_page_1, toc_pages_seen=1)
    assert not is_end_of_toc(toc_page_2, toc_pages_seen=1)
    # Body prose / Chapter 1 triggers end-of-TOC
    assert is_end_of_toc(chapter_1_body, toc_pages_seen=2)


def test_ui_renders_book_checklist_overlay():
    from pageturn.ui import BANNER_H, BODY_H, CANVAS_H, CANVAS_W, PREVIEW_W

    frame = np.full((600, 800, 3), 220, np.uint8)
    status = Status(
        stage_title="BACK COVER",
        stage_subtitle="place back cover",
        book_banner="NEW BOOK CHECKLIST",
        pages_on_file="28-29, 150-151",
        pages_session="viii-ix",
        hand_guard_on=True,
        checklist=[
            ("Front Cover", "done"),
            ("Back Cover", "current"),
            ("Spine", "todo"),
            ("Title Page", "todo"),
            ("Copyright Page", "todo"),
            ("Table Of Contents", "todo"),
        ],
    )
    canvas = render(frame, status, 10.0)
    assert canvas.shape == (CANVAS_H, CANVAS_W, 3)
    # Right sidebar sits to the right of PREVIEW_W on a black background, never covering the camera preview.
    sidebar_bg = canvas[BANNER_H + BODY_H - 5, PREVIEW_W + 5]
    assert tuple(int(c) for c in sidebar_bg) == (0, 0, 0)
    # Center of the preview pane shows the unobstructed bright camera frame (220, 220, 220).
    preview_center = canvas[BANNER_H + BODY_H // 2, PREVIEW_W // 2]
    assert tuple(int(c) for c in preview_center) == (220, 220, 220)


def test_library_tracks_pages_across_multiple_sessions_without_overwriting(tmp_path):
    from pageturn.library import format_page_ranges

    assert format_page_ranges(["ix", "viii", "29", "28", "150", "151", "155", "28"]) == "viii-ix, 28-29, 150-151, 155"

    lib = BookLibrary(tmp_path / "library.sqlite")
    book_id = lib.create_book(scan_dir=tmp_path / "scan1", metadata=BookMetadata(title="Multi Session Book"))
    lib.record_capture(book_id, 1, "front_cover", [], "capture_0001.jpg", scan_dir=tmp_path / "scan1")
    lib.record_capture(book_id, 2, "body", ["10", "11"], "capture_0002.jpg", scan_dir=tmp_path / "scan1")
    # Second session reuses capture_index 1 & 2, which must NOT overwrite scan1's records!
    lib.record_capture(book_id, 1, "body", ["12", "13"], "capture_0001.jpg", scan_dir=tmp_path / "scan2")
    lib.record_capture(book_id, 2, "body", ["viii", "ix"], "capture_0002.jpg", scan_dir=tmp_path / "scan2")

    pages = lib.scanned_pages(book_id)
    assert pages["arabic"] == [10, 11, 12, 13]
    assert pages["roman"] == ["viii", "ix"]
    assert pages["summary"] == "viii-ix, 10-13"
    assert pages["body_captures"] == 3
    assert pages["sessions"] == 2
    entry = lib.get_book(book_id)
    assert entry is not None and entry.scanned_pages == "viii-ix, 10-13" and entry.capture_count == 4
    lib.close()


def test_spoken_flag_label_uses_role_or_printed_page_numbers(tmp_path):
    from pageturn.pipeline import CaptureRecord
    from pageturn.scanner import Scanner

    cov = CaptureRecord(1, tmp_path / "c1.jpg", 100.0, False, role="front_cover")
    assert Scanner._spoken_flag_label(cov) == "Check front cover"

    spine = CaptureRecord(3, tmp_path / "c3.jpg", 100.0, False, role="spine")
    assert Scanner._spoken_flag_label(spine) == "Check spine"

    spread_rec = CaptureRecord(
        12, tmp_path / "c12.jpg", 100.0, False, role="body",
        result=OcrResult(pages=[PageText("left", "28", "a"), PageText("right", "29", "b")]),
    )
    assert Scanner._spoken_flag_label(spread_rec) == "Check pages 28 to 29"

    unnumbered = CaptureRecord(13, tmp_path / "c13.jpg", 100.0, False, role="body")
    assert Scanner._spoken_flag_label(unnumbered) == "Check capture 13"


def test_flag_alert_formats_roman_labels_and_does_not_speak_capture_numbers(tmp_path):
    from pageturn.detector import DetectorConfig
    from pageturn.ocr.base import OcrResult, PageText
    from pageturn.pipeline import CaptureRecord, Pipeline
    from pageturn.scanner import Scanner
    from stubs import StubOcr

    rec = CaptureRecord(
        index=7,
        image_path=tmp_path / "c7.jpg",
        sharpness=1000.0,
        low_confidence_capture=True,
        role="body",
        result=OcrResult(pages=[PageText("left", "viii", "a"), PageText("right", "ix", "b")]),
        issues=["page never fully settled before capture"],
    )
    assert Scanner._spoken_flag_label(rec) == "Check pages viii to ix"

    spoken = []
    played = []
    class _CueSpy:
        def play(self, name):
            played.append(name)
        def say(self, text, delay_s=0.0):
            spoken.append(text)

    pipe = Pipeline(tmp_path / "s", StubOcr("stub", {}), workers=1, pdf_layout=None)
    scanner = Scanner(None, pipe, _CueSpy(), None, DetectorConfig())
    scanner.on_result(rec)
    pipe.close()
    assert played == ["flag"]
    assert spoken == []
    assert "pages viii to ix" in scanner.status.flag_text
