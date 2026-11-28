"""Local OCR with Apple's Vision framework (macOS only; runs on the Neural Engine/GPU)."""

import sys
from pathlib import Path

from .base import OcrResult
from .layout import Line, layout_result


class AppleVisionOcr:
    def __init__(self, languages: tuple[str, ...] = ("en-US",), min_text_height: float = 0.005):
        if sys.platform != "darwin":
            raise RuntimeError("The Apple Vision backend only runs on macOS")
        try:
            import Vision  # noqa: F401  (pyobjc-framework-Vision)
        except ImportError as e:
            raise RuntimeError("Install the macOS extras: uv sync --extra macos") from e
        self.name = "apple-vision"
        self.languages = list(languages)
        self.min_text_height = min_text_height

    def read(self, image_path: Path) -> OcrResult:
        import Vision
        from Foundation import NSURL

        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
            NSURL.fileURLWithPath_(str(image_path)), None
        )
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(True)
        request.setRecognitionLanguages_(self.languages)
        request.setMinimumTextHeight_(self.min_text_height)
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision text recognition failed: {error}")

        lines = []
        for obs in request.results() or []:
            candidate = obs.topCandidates_(1)[0]
            box = obs.boundingBox()  # normalized, origin bottom-left
            x0, y0 = box.origin.x, box.origin.y
            lines.append(Line(
                text=str(candidate.string()),
                confidence=float(candidate.confidence()),
                x0=x0, x1=x0 + box.size.width,
                y0=1 - (y0 + box.size.height), y1=1 - y0,
            ))
        return layout_result(lines)
