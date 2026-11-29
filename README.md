# pageturn

Hands-free book scanning with an overhead document camera. Watch the screen and listen: when a page
is still and in focus, `pageturn` saves the sharpest frame, plays a chime, and shows a big green
**TURN PAGE**. Background worker threads run Apple Vision OCR locally while you turn pages,
showing live queue progress in the footer and exporting `book.txt` + a searchable `book.pdf`.

## Setup (Apple Silicon Mac + IPEVO V4K)

```bash
uv sync --extra macos          # installs Apple Vision, AVFoundation, and PDF dependencies
uv run pageturn cameras        # lists cameras with macOS device names (e.g. 0: IPEVO V4K)
uv run pageturn scan --source 0
```

macOS will ask to let your terminal use the camera the first time. Press `Esc` or `q` to finish
(shutdown waits for all queued OCR workers, writes outputs, and builds `book.pdf`).

Each scan writes to `scans/<timestamp>/`:
- `book.txt` — combined OCR text (with YAML bibliographic header when `--identify` is used)
- `book.pdf` — searchable PDF with page images, invisible aligned OCR text layer, and bookmarks
- `metadata.json` — extracted bibliographic metadata & Table of Contents (`--identify` mode)
- `flagged.json` — pages needing human review
- `pages/capture_NNNN.{jpg,json}` — upright JPEGs plus structured pages and raw Vision line boxes

## Features & Commands

### Upright live preview & capture (`--rotate`)
Books are naturally oriented right-side up to the operator, which is often upside down to an
overhead camera. `pageturn` auto-detects text orientation on the first still page and rotates both
the live preview and saved JPEGs upright (`--rotate auto|0|90|180|270`; press `r` anytime to
rotate 90° manually).

### Real-time local hand guard (`--hand-guard`)
On macOS, `pageturn` runs Apple Vision's Neural Engine hand-pose detector
(`VNDetectHumanHandPoseRequest`, ~14 ms/frame, zero extra model downloads) while a page is
settling. If a hand or thumb is resting on the page, capture is blocked, occluded frames are
discarded, and the preview flashes a red **REMOVE HAND** banner with a bounding box around the
hand (automatically disabled during **Spine** capture; toggle anytime with `h` or pass
`--hand-guard off`).

### Book identification, SQLite library & visual checklist (`--identify`)
```bash
uv run pageturn scan --source 0 --identify
uv run pageturn library        # list books tracked in scans/library.sqlite
```

The live scanner opens **fullscreen** by default (pass `--windowed` to start in a normal window,
or press `f` anytime to toggle fullscreen) with the camera preview unobstructed on the left and a
black right-hand sidebar showing the checklist, scanned pages, status, and shortcut keys.

When `--identify` is enabled:
- The right-hand sidebar displays the **Book Checklist** covering **Front Cover**,
  **Back Cover**, **Spine**, **Title Page**, **Copyright Page**, and **Table of Contents**
  (multi-page), plus **Scanned Pages** already on file in `library.sqlite` and captured in the
  current session. Boxes tick off as each item is captured (press `c` for immediate capture or
  `Space`/`Enter` to skip or finish TOC).
- **Known-book recognition:** Early captures are matched against `scans/library.sqlite` by ISBN,
  normalized title, or cover-text fingerprint. Recognized books automatically tick off items
  already on file and resume into body scanning.
- **Automatic end-of-TOC detection:** Once at least one TOC page is captured, crossing into dense
  body prose / Chapter 1 / page 1 automatically reclassifies that capture as a body page and
  completes the checklist.
- Bibliographic metadata (title, subtitle, authors, publisher, year, checksum-validated ISBNs,
  LCCN, edition, TOC) is extracted locally by heuristics (or via an LLM when `--llm-model` is set).

### Searchable PDF (`book.pdf` & `pageturn pdf`)
Generated automatically at the end of every scan (`--pdf-layout page` splits spreads along the
detected gutter into portrait pages ordered front cover → frontmatter → body → back cover → spine;
use `--pdf-layout spread` to keep full spreads or `--no-pdf` to skip). Rebuild anytime:

```bash
uv run pageturn pdf scans/<timestamp> --layout page
```

### Cloud refinement & selective escalation (`refine`)
Local Apple Vision is the default (0.25–0.35s/spread, $0, full bounding boxes). For higher
accuracy on dense serifs, footnotes, or deep paperback gutters, opt into the two-tier cloud
workflow (supports `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or
`PAGETURN_LLM_API_KEY`):

```bash
# Live during scan (Apple Vision + Gemini Flash-Lite, escalating <0.94 agreement to Gemini Flash):
uv run pageturn scan --source 0 --second-opinion refine --llm-model gemini-flash-lite-latest

# Or post-scan on an existing folder (preserves Vision boxes for book.pdf):
uv run pageturn refine scans/<timestamp> --llm-model gemini-flash-lite-latest
```

`--second-opinion compare` and `--second-opinion escalate` also remain available, and any local
OpenAI-compatible server (Ollama, LM Studio, `mlx_vlm.server`) works via `--llm-base-url`.

## How it works

1. **Gate (local, no model).** Each frame gets `change` (motion), `sharpness` (top-5% gradient),
   `ink` (local contrast to tell blank pages from blurry ones), and `paper` (CIELAB low-chroma
   bright paper fraction to ignore an empty desk). A capture fires once the scene is still and
   sharpness has plateaued (~0.20–0.26s after the page stops). Cumulative turn motion + novelty
   gating ignores hand waves and post-capture page relaxation drift.
2. **Cues & Queue UI.** Chime and green **TURN PAGE** banner on capture; amber **HOLD STILL**
   while settling; red banner + buzz + delayed spoken `"Check page N"` on flags. The footer
   displays live background OCR progress (`done / queued / pending / flagged`).
3. **OCR & Layout.** Apple Vision runs in accurate mode (warmed up off the main thread at startup
   so capture 1 is fast). Spreads split along a slanted gutter line (`MIN_GUTTER_WIDTH = 0.004`
   for tight paperbacks), headers/footers/corners are scanned for printed page numbers, wrapped
   hyphens are rejoined, and sequence checks tolerate a single missing spread label while still
   flagging repeated or skipped spreads.

## Real-hardware findings (M4 Pro + IPEVO V4K)

Tested on an Apple Silicon M4 Pro (24 GB) with an overhead IPEVO V4K (`3264x2448 @ 15 fps`):
- **Capture timing:** Median settle latency **0.20–0.26s** after turning, 0 empty-desk captures,
  0 missed turns, 0 preview lag, and reliable upright auto-orientation.
- **Apple Vision speed:** Startup warm-up cut Capture 1 OCR from ~28s down to **~0.42s**, with
  subsequent spreads at **0.24–0.35s**.
- **OCR benchmark (6 representative real spreads: dense footnotes, blank verso, 7° tilt, italics,
  deep paperback gutter shadow):**
  - **Apple Vision (local):** **0.25–0.37s/spread**, $0. Great speed and layout boxes, but makes
    occasional silent `confidence=1.00` errors on serif digits (`3→9`), quote diacritics, and
    spine-tucked letters in deep paperback gutters.
  - **Local Ollama `gemma3:4b`:** **8.4–20.5s/spread** (~54 tok/s), frequently drops the right
    page of a two-page spread (word agreement ~0.50). Not recommended for full-spread OCR, though
    fast (~2–3s) for one-time `--identify` metadata JSON extraction from Vision text.
  - **Gemini `gemini-flash-lite-latest` (full OCR):** **5.4s/spread** (~1,348 in / ~1,188 out
    tokens, ~**$0.09 per 300-page book**). Fixed the serif digit swaps, quote artifacts, and
    deep-gutter words while achieving **99.1–99.8% agreement** with `gemini-flash-latest`.
    More accurate and comparable in cost to image+text diff prompting because a 2048px JPEG costs
    only ~1,025 input tokens.
  - **Hybrid `refine` workflow (Apple Vision + Flash-Lite, escalating `<0.94` agreement to
    `gemini-flash-latest`):** Automatically flagged only the deep-gutter spread (`0.913`
    agreement vs `0.962–0.986` on clean spreads), totaling **~$0.12 per 300-page book**.

## Tuning & Benchmarking

```bash
uv run pageturn scan --source 0 --debug --trace run.csv
uv run pageturn bench scans/<timestamp>/pages --engine vision --engine llm --llm-model gemini-flash-lite-latest
```

Replay a recorded clip without turning pages via `--source clip.mp4 --fast`.

## Tests

```bash
uv sync --extra macos --extra dev && uv run pytest
```

Tests cover the detector state machine (autofocus, hand waves, empty desk, page-relaxation drift),
slanted-gutter layout & page-number extraction, Apple Vision warm-up & 4-way orientation,
pipeline sequence checks & refine/escalate modes, SQLite book library & end-of-TOC detection,
bibliographic metadata extraction, searchable PDF generation, and end-to-end synthetic scans.

## Still to verify live

- Live physical camera run of `--identify` (full 6-item checklist + known-book recognition from
  `library.sqlite` + automatic end-of-TOC transition on a real multi-page Table of Contents).
- Live run of `pageturn refine` on a full multi-chapter scan.
