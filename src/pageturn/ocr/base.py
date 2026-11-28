from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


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

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class OcrBackend(Protocol):
    name: str

    def read(self, image_path: Path) -> OcrResult: ...
