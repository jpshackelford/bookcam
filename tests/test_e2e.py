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
    # (BANNER_H = 120 in ui.py)
    last_view = shown_frames[-1][120:-70]
    assert last_view[15:35, 15:35].mean() < last_view[-35:-15, -35:-15].mean() - 50
