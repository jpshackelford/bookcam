import json

import numpy as np
from stubs import StubOcr, spread

from pageturn.ocr import Line, OcrResult, PageText
from pageturn.pipeline import Pipeline, agreement

IMAGE = np.full((40, 60, 3), 200, np.uint8)


def run(tmp_path, primary, count, verifier=None, mode="compare"):
    seen = []
    pipeline = Pipeline(tmp_path, primary, verifier, mode, workers=3, on_result=seen.append)
    for i in range(count):
        pipeline.submit(i, IMAGE, sharpness=1000.0 + i, low_confidence=False)
    return pipeline.close(), seen


def test_results_are_written_in_page_order(tmp_path):
    primary = StubOcr("stub", {0: spread(0, 1), 1: spread(2, 3), 2: spread(4, 5)}, delays={0: 0.2})
    records, _ = run(tmp_path, primary, 3)
    book = (tmp_path / "book.txt").read_text()
    assert book.index("words on page 1") < book.index("words on page 2") < book.index("words on page 5")
    assert json.loads((tmp_path / "flagged.json").read_text()) == []
    data = json.loads((tmp_path / "pages" / "capture_0001.json").read_text())
    assert data["pages"][1]["label"] == "3" and (tmp_path / "pages" / "capture_0001.jpg").exists()


def test_page_number_jump_is_flagged_even_when_results_finish_out_of_order(tmp_path):
    primary = StubOcr("stub", {0: spread(0, 1), 1: spread(2, 3), 2: spread(6, 7)}, delays={1: 0.4})
    records, seen = run(tmp_path, primary, 3)
    assert records[0].issues == [] and records[1].issues == []
    assert "jump from 3 to 6" in records[2].issues[0]
    assert any(r.index == 2 and r.issues for r in seen)  # the operator is told about it
    flagged = json.loads((tmp_path / "flagged.json").read_text())
    assert [f["capture"] for f in flagged] == [2]


def test_repeated_page_is_flagged(tmp_path):
    records, _ = run(tmp_path, StubOcr("stub", {0: spread(2, 3), 1: spread(2, 3)}), 2)
    assert "jump from 3 to 2" in records[1].issues[0]


def test_unnumbered_pages_are_not_flagged(tmp_path):
    unnumbered = OcrResult(pages=[], legible=True)
    records, _ = run(tmp_path, StubOcr("stub", {0: spread(0, 1), 1: unnumbered, 2: spread(4, 5)}), 3)
    assert all(not r.issues for r in records)


def test_ocr_exception_becomes_a_flag_not_a_crash(tmp_path, capsys):
    records, _ = run(tmp_path, StubOcr("stub", {0: spread(0, 1), 1: RuntimeError("boom")}), 2)
    assert records[1].issues == ["OCR error: boom"] and records[1].result is None
    assert "boom" in capsys.readouterr().err


def test_escalation_replaces_flagged_page_with_the_stronger_engine(tmp_path):
    local = StubOcr("local", {0: spread(0, 1), 1: spread(2, 3, legible=False, issues=["low confidence"], text="garbled")})
    strong = StubOcr("strong", {1: spread(2, 3, text="clean text")})
    records, _ = run(tmp_path, local, 2, strong, mode="escalate")
    assert records[1].issues == []
    assert records[1].result.pages[0].text == "clean text"
    assert "re-read by strong" in records[1].notes[0]
    assert records[0].verifier_result is None  # unflagged pages never leave the local engine


def test_escalation_that_also_fails_stays_flagged(tmp_path):
    bad = dict(legible=False, issues=["blurred"])
    local = StubOcr("local", {0: spread(0, 1, **bad)})
    strong = StubOcr("strong", {0: spread(0, 1, **bad)})
    records, _ = run(tmp_path, local, 1, strong, mode="escalate")
    assert records[0].needs_attention and "strong also could not read it" in records[0].issues[-1]


def test_compare_mode_flags_disagreement_only(tmp_path):
    a = StubOcr("a", {0: spread(0, 1, text="one two three four five"), 1: spread(2, 3, text="one two three four five")})
    b = StubOcr("b", {0: spread(0, 1, text="one two three four five"), 1: spread(2, 3, text="one tuo three for five")})
    records, _ = run(tmp_path, a, 2, b, mode="compare")
    assert records[0].issues == []
    assert "disagree" in records[1].issues[0]


def test_agreement_scores():
    same = spread(0, 1, text="the cat sat")
    assert agreement(same, same) == 1.0
    assert agreement(same, spread(0, 1, text="completely different words")) < 0.5
    assert agreement(OcrResult(pages=[]), OcrResult(pages=[])) == 1.0


def test_raw_vision_lines_are_stored_in_capture_json(tmp_path):
    raw = OcrResult(
        pages=[PageText("single", "12", "hello world")],
        legible=True,
        lines=[Line("hello world", 0.98765, 0.1, 0.2, 0.8, 0.24)],
    )
    run(tmp_path, StubOcr("stub", {0: raw}), 1)
    data = json.loads((tmp_path / "pages" / "capture_0000.json").read_text())
    assert data["lines"] == [
        {"text": "hello world", "confidence": 0.9877, "box": {"x0": 0.1, "y0": 0.2, "x1": 0.8, "y1": 0.24}}
    ]


def test_sequence_check_tolerates_missing_spread_label_with_note(tmp_path):
    def half_labeled(left, right):
        return OcrResult(pages=[
            PageText("left", None if left is None else str(left), "left words"),
            PageText("right", None if right is None else str(right), "right words"),
        ])

    primary = StubOcr("stub", {
        0: half_labeled(98, None),
        1: half_labeled(100, None),
        2: half_labeled(None, 103),
        3: spread(104, 105),
    })
    records, _ = run(tmp_path, primary, 4)
    assert all(not r.issues for r in records)
    assert any("right page" in n for n in records[0].notes)
    assert any("left page" in n for n in records[2].notes)


def test_sequence_check_tolerates_blank_facing_page_but_flags_multi_page_skip(tmp_path):
    single95 = OcrResult(pages=[PageText("single", "95", "chapter start")])
    # Blank verso p. 94 facing p. 95 is tolerated with a note.
    records_ok, _ = run(tmp_path / "ok", StubOcr("stub", {0: spread(92, 93), 1: single95, 2: spread(96, 97)}), 3)
    assert all(not r.issues for r in records_ok)
    assert any("94" in n for n in records_ok[1].notes)

    # Skipping spread 92-93 (from 90-91 to single 95) is still flagged.
    half90 = OcrResult(pages=[PageText("left", "90", "a"), PageText("right", None, "b")])
    records_gap, _ = run(tmp_path / "gap", StubOcr("stub", {0: half90, 1: single95}), 2)
    assert records_gap[1].issues and "jump from 91 to 95" in records_gap[1].issues[0]


def test_sequence_check_flags_repeated_spread_even_with_missing_label(tmp_path):
    half99 = OcrResult(pages=[PageText("left", None, "a"), PageText("right", "99", "b")])
    records, _ = run(tmp_path, StubOcr("stub", {0: spread(98, 99), 1: half99}), 2)
    assert records[1].issues and "repeated" in records[1].issues[0]


def test_refine_mode_preserves_vision_lines_and_escalates_only_low_agreement(tmp_path):
    from pageturn.ocr import Line, OcrResult, PageText

    boxes = [Line("The quick brown fox jumps over the lazy dog", 1.0, 0.1, 0.2, 0.9, 0.25)]
    # Page 1: Vision has 1 minor digit error -> Flash-Lite agrees at >0.94 -> refined cleanly, NO escalation
    body_tail = "the chronicle reports that the quick brown fox jumps cleanly over the lazy dog every single winter morning across the northern valley"
    vis_1 = OcrResult(pages=[PageText("single", "1", f"In 1969 {body_tail}")], lines=boxes)
    lite_1 = OcrResult(pages=[PageText("single", "1", f"In 1369 {body_tail}")], lines=[])
    # Page 2: Vision lost spine-edge words -> Flash-Lite disagrees (<0.94) -> escalates to Flash
    vis_2 = OcrResult(pages=[PageText("single", "2", "chewed altitude lowing wilbert end eater ase se")], lines=boxes)
    lite_2 = OcrResult(pages=[PageText("single", "2", "schewed multitude following two filbert bread weather house house")], lines=[])
    flash_2 = OcrResult(pages=[PageText("single", "2", "eschewed multitude following two filbert bread weather house house")], lines=[])

    primary = StubOcr("apple-vision", {1: vis_1, 2: vis_2})
    verifier = StubOcr("llm:gemini-flash-lite-latest", {1: lite_1, 2: lite_2})
    escalator = StubOcr("llm:gemini-flash-latest", {2: flash_2})

    pipe = Pipeline(tmp_path, primary, verifier=verifier, verify_mode="refine", escalator=escalator, workers=1, pdf_layout=None)
    pipe.submit(1, np.full((120, 160, 3), 240, np.uint8), sharpness=500.0, low_confidence=False)
    pipe.submit(2, np.full((120, 160, 3), 240, np.uint8), sharpness=500.0, low_confidence=False)
    records = pipe.close()

    # Page 1 used Flash-Lite text, kept Vision lines, never called escalator
    assert "1369" in records[0].result.full_text
    assert len(records[0].result.lines) == 1
    assert not records[0].needs_attention
    assert any("refined by" in n for n in records[0].notes) and not any("escalated" in n for n in records[0].notes)
    assert any("escalated to" in n for n in records[1].notes)

    # Page 2 escalated to Flash, got "eschewed", kept Vision lines, cleared flag
    assert "eschewed" in records[1].result.full_text
    assert len(records[1].result.lines) == 1
    assert not records[1].needs_attention


def test_post_scan_refine_command_updates_text_and_rebuilds_pdf(tmp_path):
    from pageturn.ocr import Line, OcrResult, PageText
    from pageturn.pipeline import refine_scan

    boxes = [Line("In 1969 the quick brown fox jumps over the lazy dog", 1.0, 0.1, 0.2, 0.9, 0.25)]
    vis = OcrResult(pages=[PageText("single", "1", "In 1969 the chronicle reports that the quick brown fox jumps cleanly over the lazy dog every single winter morning across the northern valley")], lines=boxes)
    pipe = Pipeline(tmp_path, StubOcr("apple-vision", {1: vis}), workers=1, pdf_layout="page")
    pipe.submit(1, np.full((120, 160, 3), 240, np.uint8), sharpness=500.0, low_confidence=False)
    pipe.close()
    assert "1969" in (tmp_path / "book.txt").read_text()

    lite = OcrResult(pages=[PageText("single", "1", "In 1369 the chronicle reports that the quick brown fox jumps cleanly over the lazy dog every single winter morning across the northern valley")], lines=[])
    recs, stats = refine_scan(tmp_path, StubOcr("llm:flash-lite", {1: lite}), escalator=None, workers=1, pdf_layout="page")
    assert stats["refined"] == 1 and stats["escalated"] == 0 and stats["flagged"] == 0
    assert "1369" in (tmp_path / "book.txt").read_text()
    assert len(recs[0].result.lines) == 1  # Vision boxes preserved
    assert (tmp_path / "book.pdf").exists()


def test_roman_numeral_labels_do_not_crash_pipeline_close_and_library(tmp_path):
    from pageturn.library import BookLibrary

    lib = BookLibrary(tmp_path / "library.sqlite")
    roman = OcrResult(pages=[
        PageText("left", "viii", "Preface left page text"),
        PageText("right", "ix", "Preface right page text"),
    ])
    ocr = StubOcr("stub", {1: roman})
    pipe = Pipeline(tmp_path / "scan", ocr, workers=1, pdf_layout=None, library=lib)
    pipe.submit(1, np.full((120, 180, 3), 240, np.uint8), sharpness=50000.0, low_confidence=False, role="body")
    records = pipe.close()
    assert records[0].labels == []
    assert records[0].all_labels == ["viii", "ix"]
    assert len(lib.list_books()) == 1
    lib.close()


def test_refine_falls_back_to_proofread_on_recitation_block(tmp_path):
    from pageturn.ocr.llm import RecitationBlockedError

    class _RecitationVerifier:
        name = "llm:gemini-flash-lite-latest"

        def read(self, image_path):
            raise RecitationBlockedError("Model blocked verbatim transcription (content_filter: RECITATION)")

        def proofread(self, image_path, local_result):
            patched = [PageText(p.position, p.label, p.text.replace("Bommary", "Rosemary")) for p in local_result.pages]
            return OcrResult(pages=patched, legible=True, issues=[], lines=local_result.lines)

    primary_res = OcrResult(pages=[PageText("single", None, "Edited by Bommary Horrox")])
    pipe = Pipeline(
        tmp_path / "scan",
        StubOcr("vision", {1: primary_res}),
        verifier=_RecitationVerifier(),
        verify_mode="refine",
        workers=1,
        pdf_layout=None,
    )
    pipe.submit(1, np.full((120, 180, 3), 240, np.uint8), sharpness=50000.0, low_confidence=False, role="back_cover")
    records = pipe.close()
    assert not records[0].needs_attention
    assert "Rosemary Horrox" in records[0].result.full_text
    assert any("proofread-patch fallback" in n for n in records[0].notes)
