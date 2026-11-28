import json

import numpy as np
from stubs import StubOcr, spread

from pageturn.ocr import OcrResult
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
