"""A stand-in OCR engine (Apple Vision cannot run off macOS) returning preset results per capture."""

import re
import time
from pathlib import Path

from pageturn.ocr import OcrResult, PageText


def spread(left: int, right: int, legible: bool = True, issues: list[str] | None = None,
           text: str | None = None) -> OcrResult:
    return OcrResult(
        pages=[PageText("left", str(left), text or f"words on page {left}"),
               PageText("right", str(right), text or f"words on page {right}")],
        legible=legible, issues=issues or [],
    )


class StubOcr:
    def __init__(self, name: str, results: dict[int, OcrResult | Exception], delays: dict[int, float] | None = None):
        self.name = name
        self.results = results
        self.delays = delays or {}

    def read(self, image_path: Path) -> OcrResult:
        index = int(re.search(r"capture_(\d+)", image_path.name).group(1))
        time.sleep(self.delays.get(index, 0))
        result = self.results[index]
        if isinstance(result, Exception):
            raise result
        return result
