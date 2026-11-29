import pytest
from harness import run_detector
from synth import FPS, PageSpec, build_footage

from pageturn.detector import DetectorConfig, Observation, PageDetector, Phase
from pageturn.metrics import FrameAnalyzer


@pytest.fixture(scope="module")
def book():
    specs = [PageSpec(1), PageSpec(2), PageSpec(3, blank=True), PageSpec(4, hand_wave_s=0.8), PageSpec(5, focus_s=1.0)]
    frames, truth = build_footage(specs)
    return frames, truth, run_detector(frames)


def test_exactly_one_capture_per_page_in_order(book):
    _, truth, found = book
    assert len(found) == len(truth)
    for f, t in zip(found, truth):
        assert t.turn_end_t <= f.capture.t <= t.still_end_t


def test_capture_follows_focus_closely(book):
    _, truth, found = book
    plain_pages = [0, 1, 2, 4]  # page 3 has a hand wave that legitimately delays the capture
    for i in plain_pages:
        assert found[i].capture.t - truth[i].focus_done_t < 0.3, f"page {i} captured too late"


def test_captured_frame_is_among_the_sharpest_of_its_page(book):
    frames, truth, found = book
    analyzer = FrameAnalyzer()
    for f, t in zip(found, truth):
        if t.page == 2:
            continue  # blank page has no text to measure
        window = range(int(t.turn_end_t * FPS), int(t.still_end_t * FPS))
        best = max(analyzer.analyze(frames[i]).sharpness for i in window)
        assert f.capture.sharpness >= 0.97 * best, f"page {t.page} captured a blurry frame"


def test_hand_wave_over_a_still_page_does_not_capture_it_twice(book):
    _, truth, found = book
    in_wave_page = [f for f in found if truth[3].turn_end_t < f.capture.t <= truth[3].still_end_t]
    assert len(in_wave_page) == 1
    assert in_wave_page[0].capture.t > truth[3].turn_end_t + 0.8  # not during the wave


def test_blank_page_is_not_held_up_waiting_for_sharpness(book):
    _, _, found = book
    assert found[2].capture.reason == "settled"
    assert found[2].capture.settle_s < 1.0


def test_page_that_never_focuses_is_captured_late_and_marked_low_confidence():
    frames, truth = build_footage([PageSpec(1), PageSpec(2), PageSpec(3, blur_forever=5.0, hold_s=4.0)])
    found = run_detector(frames)
    assert [f.capture.low_confidence for f in found] == [False, False, True]
    assert found[2].capture.reason == "timeout"
    assert found[2].capture.settle_s >= DetectorConfig().max_settle_s


def _feed(detector, rows):
    out = []
    for i, (change, sharp, novelty) in enumerate(rows):
        out.append(detector.update(Observation(i / FPS, change, sharp, 100.0, novelty, payload=i)))
    return out


def test_waits_while_sharpness_is_still_climbing():
    detector = PageDetector()
    climbing = [(0.0, 100 * (1.5 ** k), None) for k in range(12)]
    assert not any(_feed(detector, climbing))
    settled = [(0.0, 100 * 1.5 ** 11, None)] * 10
    captures = [c for c in _feed(PageDetector(), climbing + settled) if c]
    assert len(captures) == 1
    assert captures[0].payload >= 11  # a frame from the plateau, not mid-climb


def test_returns_to_waiting_for_a_turn_after_capture():
    detector = PageDetector()
    _feed(detector, [(0.0, 1000, None)] * 15)
    assert detector.phase is Phase.WAIT_TURN


def test_slow_camera_still_captures_on_the_plateau_not_the_timeout():
    detector = PageDetector()
    slow = 1 / 8  # a heavy analysis load can drop the effective rate to ~8 fps
    rows = [(0.0, 5000.0, None)] * 20
    captures = [c for c in (detector.update(Observation(i * slow, ch, sh, 100.0, nov, payload=i))
                            for i, (ch, sh, nov) in enumerate(rows)) if c]
    assert len(captures) == 1 and captures[0].reason == "settled"


def test_empty_desk_is_not_captured_before_or_after_book():
    import numpy as np

    frames, truth = build_footage([PageSpec(1, hold_s=1.0), PageSpec(2, blank=True, hold_s=1.0)])
    h, w = frames[0].shape[:2]
    # Warm wooden desk (BGR) before the book is placed, and dark desk after it is removed.
    wood_desk = [np.full((h, w, 3), (45, 115, 195), np.uint8)] * 45
    dark_desk = [np.full((h, w, 3), (40, 40, 40), np.uint8)] * 45
    found = run_detector(wood_desk + frames + dark_desk)
    assert len(found) == 2
    assert found[0].frame_index >= len(wood_desk)
    assert found[1].frame_index < len(wood_desk) + len(frames)


def test_page_relaxation_drift_after_capture_does_not_double_capture():
    # Matches step3_run.csv L83-L93: small relaxation drift (peak_chg=0.0154 < 0.08) with novelty=0.105.
    detector = PageDetector()
    first_page = [(0.0, 42000.0, None)] * 10
    drift = [(0.015, 42000.0, 0.06)] * 4 + [(0.001, 42500.0, 0.105)] * 10
    caps = [c for c in _feed(detector, first_page + drift) if c]
    assert len(caps) == 1


def test_hand_wave_after_capture_does_not_double_capture():
    # Large transient motion (peak_chg=0.45 >= 0.08) returning to the same page (novelty=0.005 < 0.04).
    detector = PageDetector()
    first_page = [(0.0, 42000.0, None)] * 10
    wave = [(0.45, 10000.0, 0.50)] * 5 + [(0.001, 42000.0, 0.005)] * 10
    caps = [c for c in _feed(detector, first_page + wave) if c]
    assert len(caps) == 1


def test_hand_present_blocks_capture_and_discards_hand_frames():
    detector = PageDetector()
    # 120 frames = 4.0s (> max_settle_s=3.0s) with a hand resting on a sharp page: must never capture or time out.
    # Give the hand frames higher sharpness (99999) than the clean frames (42000) to prove they are discarded from _best.
    caps = []
    for i in range(120):
        c = detector.update(Observation(i / FPS, 0.0, 99999.0, 100.0, None, payload=i, hand_present=True))
        if c:
            caps.append(c)
    assert caps == []
    assert detector.phase is Phase.SETTLING

    # Once the hand leaves, settling starts fresh and captures a hand-free frame.
    for i in range(120, 150):
        c = detector.update(Observation(i / FPS, 0.0, 42000.0, 100.0, None, payload=i, hand_present=False))
        if c:
            caps.append(c)
    assert len(caps) == 1
    assert caps[0].reason == "settled"
    assert caps[0].payload >= 120


def test_rotate_box_cw_and_ui_hand_overlay():
    import numpy as np
    from pageturn.hands import rotate_box_cw
    from pageturn.ui import RED, Status, _banner, render

    box = (0.1, 0.2, 0.3, 0.6)
    assert rotate_box_cw(box, 0) == box
    assert rotate_box_cw(box, 1) == (0.4, 0.1, 0.8, 0.3)
    assert rotate_box_cw(box, 2) == (0.7, 0.4, 0.9, 0.8)
    assert rotate_box_cw(box, 3) == (0.2, 0.7, 0.6, 0.9)
    # 4 quarter-turns return to original (within float precision).
    b = box
    for _ in range(4):
        b = rotate_box_cw(b, 1)
    assert all(abs(a - c) < 1e-9 for a, c in zip(b, box))

    status = Status(phase=Phase.SETTLING, hand_boxes=[box])
    title, _, color = _banner(status, 10.0)
    assert title == "REMOVE HAND"
    assert color == RED
    canvas = render(np.full((480, 640, 3), 240, np.uint8), status, 10.0)
    assert canvas.shape[2] == 3


def test_reference_recalibrates_after_two_consecutive_plateau_timeouts():
    detector = PageDetector()
    # First capture (e.g. glossy cover) sets an anomalously high reference of 175000.
    high = [(0.0, 175000.0, None)] * 15
    # Two subsequent steady pages at normal paper sharpness (85000 < 0.70 * 175000) time out...
    turn = [(0.35, 10000.0, 0.40)] * 5
    steady_low = [(0.0, 85000.0, 0.30)] * 105
    # ...and the third page at 85000 must now settle fast (~0.20s), not time out again!
    caps = [c for c in _feed(detector, high + turn + steady_low + turn + steady_low + turn + steady_low[:15]) if c]
    assert len(caps) == 4
    assert caps[0].reason == "settled"
    assert caps[1].reason == "timeout"
    assert caps[2].reason == "timeout"
    assert caps[3].reason == "settled"
