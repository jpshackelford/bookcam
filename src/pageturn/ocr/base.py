from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Line:
    text: str
    confidence: float
    x0: float  # all coordinates normalized 0..1, origin top-left
    y0: float
    x1: float
    y1: float


@dataclass
class PageText:
    position: str  # "left", "right" or "single"
    label: str | None  # printed page number, if any
    text: str


@dataclass
class OcrResult:
    pages: list[PageText]
    legible: bool = True  # False when text is cut off, blurred, hidden, or low confidence
    issues: list[str] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    rotation_cw: int = 0  # extra 90-deg CW steps applied by OCR to read upright

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class OcrBackend(Protocol):
    name: str

    def read(self, image_path: Path) -> OcrResult: ...
