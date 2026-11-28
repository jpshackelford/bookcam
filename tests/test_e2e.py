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

