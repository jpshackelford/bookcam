import sys
import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision is macOS-only")


def _synthetic_page(text: str) -> np.ndarray:
    img = np.full((600, 900, 3), 245, np.uint8)
    for i, line in enumerate([
        "12",
        "CHAPTER ONE",
        text,
        "Another clear line of printed text for Vision.",
        "Final line on this synthetic test page.",
    ]):
        cv2.putText(img, line, (80, 100 + i * 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def test_apple_vision_warmup_and_auto_orientation(tmp_path):
    from pageturn.ocr.vision import AppleVisionOcr

    ocr = AppleVisionOcr()
    ocr.warm_up()

    upright = _synthetic_page("The quick brown fox jumps over the lazy dog.")
    upside_down = cv2.rotate(upright, cv2.ROTATE_180)
    path_down = tmp_path / "upside_down.jpg"
    cv2.imwrite(str(path_down), upside_down)

    result = ocr.read(path_down)
    assert result.legible
    assert result.pages[0].label == "12"
    assert "quick brown fox" in result.full_text.lower()
    # Lines must be in upright reading order (CHAPTER ONE before Final line).
    assert result.full_text.index("CHAPTER ONE") < result.full_text.index("Final line")
    assert len(result.lines) >= 4


def test_apple_vision_detect_orientation_all_four_rotations():
    from pageturn.ocr.vision import AppleVisionOcr

    ocr = AppleVisionOcr()
    upright = _synthetic_page("Orientation probe verifies upright display rotation.")
    assert ocr.detect_orientation(upright) == 0
    assert ocr.detect_orientation(cv2.rotate(upright, cv2.ROTATE_90_CLOCKWISE)) == 3
    assert ocr.detect_orientation(cv2.rotate(upright, cv2.ROTATE_180)) == 2
    assert ocr.detect_orientation(cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE)) == 1


def test_apple_hand_detector_runs_cleanly_on_synthetic_spread():
    from pageturn.hands import AppleHandDetector

    detector = AppleHandDetector()
    assert detector.available
    detector.warm_up()
    page = _synthetic_page("Clean printed text with no hand obscuring the words.")
    assert detector.detect(page) == []
