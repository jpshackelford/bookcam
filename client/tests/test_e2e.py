import csv
import json

from stubs import StubOcr, spread
from synth import PageSpec, build_footage, write_video

from pageturn.cues import Cues
from pageturn.detector import DetectorConfig
from pageturn.pipeline import Pipeline
from pageturn.scanner import Scanner
from pageturn.sources import FileSource


def test_video_in_pages_out(tmp_path):
    frames, truth = build_footage([PageSpec(1, hold_s=1.0), PageSpec(2, hold_s=1.0), PageSpec(3, hold_s=1.0)])
    video = tmp_path / "book.mp4"
    write_video(str(video), frames)

    ocr = StubOcr("stub", {1: spread(0, 1), 2: spread(2, 3), 3: spread(4, 5)})
    out = tmp_path / "scan"
    source = FileSource(str(video), realtime=False)
    pipeline = Pipeline(out, ocr, workers=2)
    cues = Cues(enabled=False)
    scanner = Scanner(source, pipeline, cues, None, DetectorConfig(), trace_path=tmp_path / "trace.csv")
    pipeline.on_result = scanner.on_result
    scanner.run()
    scanner.close()
    source.close()
    records = pipeline.close()
    cues.close()

    assert [r.index for r in records] == [1, 2, 3]
    assert all(r.image_path.exists() for r in records)
    assert (out / "book.txt").read_text().count("<!-- capture") == 6
    assert json.loads((out / "flagged.json").read_text()) == []

    with open(tmp_path / "trace.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(frames)
    assert {"change", "sharpness", "ink", "phase"} <= set(rows[0])



def test_auto_orientation_rotates_preview_and_saved_captures_without_double_flip(tmp_path):
    import cv2
    import numpy as np

    # Build a synthetic page with a distinctive dark marker in the TOP-LEFT corner, then film it upside down (180 deg).
    frames, _ = build_footage([PageSpec(1, hold_s=1.0), PageSpec(2, hold_s=1.0)])
    marked = []
    for f in frames:
        img = f.copy()
        img[0:40, 0:40] = (0, 0, 0)  # black marker at true top-left
        marked.append(cv2.rotate(img, cv2.ROTATE_180))  # camera sees it at bottom-right
    video = tmp_path / "upside_down.mp4"
    write_video(str(video), marked)

    shown_frames = []

    class CaptureWindow:
        last_key = -1
        def show(self, canvas):
            shown_frames.append(canvas)
            return True
        def close(self):
            pass

    # OCR reports rotation_cw=2 only if the image arrives still upside-down (red marker near bottom-right).
    class CheckUprightOcr:
        name = "check-upright"
        def read(self, path):
            img = cv2.imread(str(path))
            top_left = float(img[0:40, 0:40].mean())
            bot_right = float(img[-40:, -40:].mean())
            res = spread(0, 1)
            if bot_right < top_left - 50:
                res.rotation_cw = 2
            return res

    out = tmp_path / "scan"
    source = FileSource(str(video), realtime=False)
    pipeline = Pipeline(out, CheckUprightOcr(), workers=1)
    cues = Cues(enabled=False)
    scanner = Scanner(
        source, pipeline, cues, CaptureWindow(), DetectorConfig(),
        orientation_detector=lambda _frame: 2,
    )
    pipeline.on_result = scanner.on_result
    scanner.run()
    scanner.close()
    source.close()
    records = pipeline.close()
    cues.close()

    assert len(records) == 2
    assert scanner.cw_steps == 2  # idempotent: never double-flipped back to 0
    # Both saved JPEGs must have the red marker back in the TOP-LEFT corner (upright).
    for r in records:
        saved = cv2.imread(str(r.image_path))
        assert saved[0:40, 0:40].mean() < saved[-40:, -40:].mean() - 50
    # Later preview frames shown on the monitor must also have the red marker in the top-left of the image area.
    from pageturn.ui import BANNER_H, FOOTER_H, PREVIEW_W
    pane = shown_frames[-1][BANNER_H:-FOOTER_H, :PREVIEW_W]
    # Trim black letterboxing around the centered camera frame inside the left preview pane.
    non_black = np.where(pane.sum(axis=2) > 0)
    y0, y1 = int(non_black[0].min()), int(non_black[0].max()) + 1
    x0, x1 = int(non_black[1].min()), int(non_black[1].max()) + 1
    last_view = pane[y0:y1, x0:x1]
    assert last_view[15:35, 15:35].mean() < last_view[-35:-15, -35:-15].mean() - 50


def test_identify_mode_captures_frontmatter_metadata_and_pdf(tmp_path):
    import json
    import numpy as np
    from pageturn.ocr import Line, OcrResult, PageText
    from pageturn.ui import Status, render

    frames, _ = build_footage([PageSpec(1, hold_s=1.0), PageSpec(2, hold_s=1.0)])
    import cv2

    # Prepend empty desk -> dark front cover placed (sliding in over 6 frames) -> open book to page 1.
    h, w = frames[0].shape[:2]
    desk_frame = np.full((h, w, 3), (45, 115, 195), np.uint8)
    cover_frame = np.full((h, w, 3), (30, 35, 60), np.uint8)
    cv2.putText(cover_frame, "THE GREAT HISTORY", (60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (235, 235, 235), 2)

    def _slide(src, dst, n=6):
        out_frames = []
        for k in range(1, n + 1):
            cut = int(w * k / (n + 1))
            f = src.copy()
            f[:, :cut] = dst[:, w - cut:]
            out_frames.append(f)
        return out_frames

    desk = [desk_frame] * 15
    place_cover = _slide(desk_frame, cover_frame, n=6)
    cover_hold = [cover_frame] * 35
    open_book = _slide(cover_frame, frames[0], n=6)
    video = tmp_path / "identify.mp4"
    write_video(str(video), desk + place_cover + cover_hold + open_book + frames)

    # Press Space 5 times after cover is captured (around frame 32) to skip back_cover..toc -> body
    class ScriptedWindow:
        def __init__(self):
            self.last_key = -1
            self.skips_left = 5
            self.frames_seen = 0
        def show(self, canvas):
            self.frames_seen += 1
            if self.frames_seen in (45, 47, 49, 51, 53) and self.skips_left > 0:
                self.last_key = 32
                self.skips_left -= 1
            else:
                self.last_key = -1
            return True
        def close(self):
            pass

    cover_res = OcrResult(
        pages=[PageText("single", None, "THE GREAT HISTORY\nby Jane Scholar\nISBN 978-0-306-40615-7")],
        legible=True,
        lines=[
            Line("THE GREAT HISTORY", 1.0, 0.15, 0.20, 0.85, 0.30),
            Line("by Jane Scholar", 1.0, 0.25, 0.45, 0.75, 0.50),
            Line("ISBN 978-0-306-40615-7", 1.0, 0.20, 0.80, 0.80, 0.84),
        ],
    )
    ocr = StubOcr("stub", {1: cover_res, 2: spread(10, 11), 3: spread(12, 13)})
    out = tmp_path / "scan"
    source = FileSource(str(video), realtime=False)
    pipeline = Pipeline(out, ocr, workers=2, pdf_layout="page")
    cues = Cues(enabled=False)
    scanner = Scanner(source, pipeline, cues, ScriptedWindow(), DetectorConfig(), identify=True)
    pipeline.on_result = scanner.on_result
    scanner.run()
    scanner.close()
    source.close()
    records = pipeline.close()
    cues.close()

    assert [r.role for r in records] == ["front_cover", "body", "body"]
    assert pipeline.queued == 3 and pipeline.processed == 3 and pipeline.pending == 0
    assert (out / "metadata.json").exists()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["title"] == "THE GREAT HISTORY"
    assert "Jane Scholar" in meta["authors"]
    assert "9780306406157" in meta["isbn"]
    book_txt = (out / "book.txt").read_text()
    assert "title: THE GREAT HISTORY" in book_txt
    assert "<!-- capture 1 front_cover single -->" in book_txt
    assert (out / "book.pdf").exists() and (out / "book.pdf").stat().st_size > 500

    # Verify UI renders queue progress bar and identify banner cleanly
    canvas = render(frames[0], Status(captures=5, ocr_queued=5, ocr_done=3, pending=2, stage_title="FRONT COVER", stage_subtitle="place front cover"), 10.0)
    from pageturn.ui import CANVAS_H, CANVAS_W
    assert canvas.shape == (CANVAS_H, CANVAS_W, 3)


def test_known_book_recognition_skips_completed_checklist_to_body(tmp_path):
    import cv2
    import numpy as np
    from pageturn.library import BookLibrary
    from pageturn.metadata import BookMetadata
    from pageturn.ocr import Line, OcrResult, PageText

    lib = BookLibrary(tmp_path / "library.sqlite")
    book_id = lib.create_book(
        scan_dir=tmp_path / "prior_scan",
        metadata=BookMetadata(title="The Known Treatise", isbn=["9780306406157"]),
        checklist={
            "front_cover": "done",
            "back_cover": "done",
            "spine": "done",
            "title_page": "done",
            "copyright_page": "done",
            "toc": "done",
        },
    )

    frames, _ = build_footage([PageSpec(1, hold_s=1.0), PageSpec(2, hold_s=1.0)])
    h, w = frames[0].shape[:2]
    desk = np.full((h, w, 3), (45, 115, 195), np.uint8)
    cover = np.full((h, w, 3), (30, 35, 60), np.uint8)
    cv2.putText(cover, "THE KNOWN TREATISE", (60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (235, 235, 235), 2)

    def _slide(src, dst, n=6):
        out_f = []
        for k in range(1, n + 1):
            cut = int(w * k / (n + 1))
            f = src.copy()
            f[:, :cut] = dst[:, w - cut:]
            out_f.append(f)
        return out_f

    video = tmp_path / "known.mp4"
    write_video(str(video), [desk] * 15 + _slide(desk, cover) + [cover] * 35 + _slide(cover, frames[0]) + frames)

    cover_res = OcrResult(
        pages=[PageText("single", None, "THE KNOWN TREATISE\nISBN 978-0-306-40615-7")],
        lines=[Line("THE KNOWN TREATISE", 1.0, 0.1, 0.2, 0.9, 0.3)],
    )
    ocr = StubOcr("stub", {1: cover_res, 2: spread(50, 51), 3: spread(52, 53)})
    out = tmp_path / "rescan"
    source = FileSource(str(video), realtime=False)
    pipeline = Pipeline(out, ocr, workers=1, pdf_layout=None, library=lib)
    cues = Cues(enabled=False)
    # No keypresses at all: recognizing the book on capture 1 auto-skips the remaining checklist to body!
    scanner = Scanner(source, pipeline, cues, None, DetectorConfig(), identify=True, library=lib)
    pipeline.on_result = scanner.on_result
    scanner.run()
    scanner.close()
    source.close()
    records = pipeline.close()
    cues.close()

    assert [r.role for r in records] == ["front_cover", "body", "body"]
    assert pipeline.book_id == book_id
    entry = lib.get_book(book_id)
    assert entry is not None and entry.body_captures == 2
    lib.close()
