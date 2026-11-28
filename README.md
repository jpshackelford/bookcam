# pageturn

Hands-free book scanning with a document camera. Watch the screen and listen: when a page is
still and in focus, `pageturn` saves the sharpest frame, plays a chime, and shows a big green
**TURN PAGE**. OCR runs in the background, so you never wait for it. No key presses.

## Setup (Apple Silicon Mac)

```bash
uv sync --extra macos          # installs the Apple Vision bindings
uv run pageturn cameras        # find the V4K's index
uv run pageturn scan --source 0 --debug
```

macOS will ask to let your terminal use the camera the first time. Press Esc to quit.
Output goes to `scans/<timestamp>/`: `book.txt`, `flagged.json`, and `pages/` with each
capture's JPEG and JSON.

## How it works

1. **Gate (local, no model).** Each frame gets a motion score, a focus score and an ink score.
   A page is captured when the scene has been still and the focus score has stopped climbing
   (autofocus finished). The sharpest frame of that window is kept.
   A hand wave over a still page is ignored. A blank page is told apart from a blurry one by its ink score.
2. **Cues.** Chime and green banner on capture. Amber "HOLD STILL" while settling.
   A low buzz, a spoken "check page N" and a red banner when OCR flags a page.
3. **OCR (local by default).** Apple Vision in accurate mode. Spreads are split at the gutter,
   lines grouped into paragraphs, wrapped hyphens rejoined, printed page numbers read.
4. **Checks.** Each page is flagged when: text touches the image edge, a large share of
   characters has low confidence, printed page numbers do not advance by one (missed or
   repeated turn), or a second engine disagrees.

## Using a second engine

Any OpenAI-compatible endpoint works: a hosted API, or a local server (LM Studio, `mlx_vlm.server`).

```bash
export PAGETURN_LLM_API_KEY=...        # not needed for a local server
# Re-read only the pages Apple Vision flagged (cheap):
uv run pageturn scan --second-opinion escalate --llm-model <model> [--llm-base-url http://localhost:1234/v1]
# Check every page against it (most accurate, slowest):
uv run pageturn scan --second-opinion compare --llm-model <model> ...
```

## Measure before deciding

Capture a book, then compare engines on the same pages:

```bash
uv run pageturn bench scans/<timestamp>/pages --engine vision --engine llm --llm-model <model>
```

It prints seconds per page and word agreement. Throughput matters, not latency: OCR only has
to keep up with how fast you turn pages.

## Tuning

Thresholds in `DetectorConfig` (`src/pageturn/detector.py`) are set from synthetic footage, not
your camera. Run with `--debug` to see `change`, `sharp`, `ink` on screen, and `--trace run.csv` to
log every frame. Things to check on a real setup:

- Captures fire on the 3 s timeout instead of right after focus (the console says `timeout`): the
  detector never sees a calm scene. Raise `still_threshold` if sensor noise keeps `change` above it,
  or raise `plateau_tolerance` if `sharp` jitters more than 4%.
- A blank page is held up: raise or lower `blank_ink_level` (blank paper ink in `--debug`).
- A page is captured twice or a turn is missed: adjust `turn_peak` / `novelty_threshold`.
- Use `--roi x,y,w,h` to judge stillness only on the book, ignoring desk clutter.

You can replay a recorded video with `--source clip.mp4 --fast` to tune without turning pages.

## Tests

```bash
uv sync --extra dev && uv run pytest
```

Tests run the real detector on synthetic page-turn footage (autofocus ramp, hand, noise, blank
pages, hand waves, never-focusing pages), the layout logic, the pipeline, and the LLM backend
against a local server that speaks the OpenAI protocol.

## Not verified

Developed on Linux without a camera or a Mac. **Never run on real hardware:** the Apple Vision
backend, the live camera source (resolution/MJPG negotiation on macOS), audio and speech playback,
and the OpenCV window. Detector thresholds are untested on real footage.
