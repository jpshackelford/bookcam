from dataclasses import dataclass

import numpy as np

from pageturn.detector import Capture, DetectorConfig, Observation, PageDetector
from pageturn.metrics import FrameAnalyzer, change_fraction
from synth import FPS


@dataclass
class Found:
    capture: Capture
    frame_index: int


def run_detector(frames: list[np.ndarray], config: DetectorConfig = DetectorConfig()) -> list[Found]:
    analyzer, detector = FrameAnalyzer(), PageDetector(config)
    previous = captured = None
    found = []
    for i, frame in enumerate(frames):
        a = analyzer.analyze(frame)
        change = 0.0 if previous is None else change_fraction(previous, a.small)
        previous = a.small
        novelty = None if captured is None else change_fraction(captured, a.small)
        capture = detector.update(Observation(i / FPS, change, a.sharpness, a.ink, novelty, payload=(i, a.small), paper=a.paper))
        if capture:
            captured = capture.payload[1]
            found.append(Found(capture, capture.payload[0]))
    return found
