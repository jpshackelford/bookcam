import argparse
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from .cues import Cues
from .detector import DetectorConfig
from .library import BookLibrary
from .ocr import OcrBackend
from .pdf import build_pdf_from_scan
from .pipeline import Pipeline, agreement, refine_scan
from .scanner import Scanner
from .sources import list_cameras, open_source
from .ui import Window


def _parse_roi(text: str) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in text.split(","))
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x and 0 < h <= 1 - y):
        raise argparse.ArgumentTypeError("--roi must be x,y,w,h as fractions of the frame, inside 0..1")
    return x, y, w, h


def _parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def _make_llm(model: str | None, base_url: str | None) -> OcrBackend:
    from .ocr.llm import LlmOcr, resolve_llm_config

    try:
        m, url, key, effort = resolve_llm_config(model=model, base_url=base_url)
    except ValueError as e:
        sys.exit(str(e))
    return LlmOcr(m, url, key, reasoning_effort=effort)


def _make_backend(kind: str, args: argparse.Namespace) -> OcrBackend:
    if kind == "vision":
        from .ocr.vision import AppleVisionOcr

        return AppleVisionOcr()
    if kind == "llm":
        return _make_llm(args.llm_model, args.llm_base_url)
    raise ValueError(kind)


def _default_escalate_model(verifier_model: str | None, explicit: str | None) -> str | None:
    if explicit == "none":
        return None
    if explicit:
        return explicit
    if verifier_model and verifier_model.startswith("gemini-") and "lite" in verifier_model:
        return "gemini-flash-latest"
    return None


def _add_ocr_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm-model", help="model name for the OpenAI-compatible backend (e.g. gemini-flash-lite-latest)")
    p.add_argument("--llm-base-url", help="endpoint; auto-detected for gemini-*, or point at a local server")
    p.add_argument(
        "--escalate-model",
        help="stronger model for low-agreement/flagged pages in refine mode (default: gemini-flash-latest for Gemini Lite; 'none' to disable)",
    )


def cmd_scan(args: argparse.Namespace) -> None:
    out_dir = Path(args.out or Path("scans") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    primary = _make_backend(args.engine, args)
    if hasattr(primary, "warm_up"):
        threading.Thread(target=primary.warm_up, name="ocr-warmup", daemon=True).start()

    verifier = _make_backend("llm", args) if args.second_opinion else None
    escalator = None
    if args.second_opinion == "refine" and verifier is not None:
        esc_model = _default_escalate_model(getattr(verifier, "model", None), args.escalate_model)
        if esc_model:
            escalator = _make_llm(esc_model, args.llm_base_url)

    metadata_llm = None
    if args.identify and (args.llm_model or args.second_opinion):
        from .ocr.llm import resolve_llm_config

        try:
            m, url, key, _ = resolve_llm_config(model=args.llm_model, base_url=args.llm_base_url)
            metadata_llm = (m, url, key)
        except ValueError:
            pass

    library = None
    if args.identify and not args.no_library:
        lib_path = Path(args.library) if args.library else (out_dir.parent / "library.sqlite")
        library = BookLibrary(lib_path)

    hand_detector = None
    if args.hand_guard == "on":
        from .hands import AppleHandDetector

        hd = AppleHandDetector()
        if hd.available:
            hand_detector = hd
            threading.Thread(target=hd.warm_up, name="hand-warmup", daemon=True).start()

    width, height = args.resolution
    source = open_source(args.source, width, height, args.fps, realtime=not args.fast)
    extra_note = ""
    if verifier is not None:
        extra_note = f"; {args.second_opinion}: {verifier.name}"
        if escalator is not None:
            extra_note += f" -> {escalator.name}"
    if hand_detector is not None:
        extra_note += "; hand-guard: on"
    print(f"Source: {source.width}x{source.height} @ {source.fps:.0f} fps; engine: {primary.name}{extra_note}; output: {out_dir}")

    rotate = None if args.rotate == "auto" else int(args.rotate)
    if hasattr(primary, "cache_orientation"):
        primary.cache_orientation = False
    pdf_layout = None if args.no_pdf else args.pdf_layout
    pipeline = Pipeline(
        out_dir, primary, verifier, args.second_opinion or "compare", args.workers,
        pdf_layout=pdf_layout, metadata_llm=metadata_llm, escalator=escalator, library=library,
    )
    scanner = Scanner(
        source, pipeline, Cues(not args.no_sound, not args.no_speech),
        None if args.no_window else Window(fullscreen=not args.windowed), DetectorConfig(),
        roi=args.roi, crop=args.crop, debug=args.debug,
        trace_path=Path(args.trace) if args.trace else None, idle_exit_s=args.idle_exit,
        rotate=rotate, orientation_detector=getattr(primary, "detect_orientation", None),
        identify=args.identify, library=library, hand_detector=hand_detector,
    )
    pipeline.on_result = scanner.on_result
    try:
        scanner.run()
    except KeyboardInterrupt:
        pass
    finally:
        scanner.close()
        source.close()
    print(f"Waiting for {pipeline.pending} page(s) still being read...")
    records = pipeline.close()
    if library is not None:
        library.close()
    scanner.cues.play("done")
    flagged = [r for r in records if r.needs_attention]
    print(f"\n{len(records)} captures, {len(flagged)} need a look. Text: {out_dir / 'book.txt'}")
    if pipeline.metadata is not None:
        meta = pipeline.metadata
        print(f"Metadata: {out_dir / 'metadata.json'}  (title={meta.title!r}, authors={meta.authors}, year={meta.year}, isbn={meta.isbn})")
    if pipeline.pdf_path is not None:
        print(f"Searchable PDF: {pipeline.pdf_path}")
    for r in flagged:
        print(f"  capture {r.index} ({r.image_path.name}): {'; '.join(r.issues)}")
    scanner.cues.close()


def cmd_cameras(_: argparse.Namespace) -> None:
    for line in list_cameras() or ["No cameras found."]:
        print(line)


def cmd_pdf(args: argparse.Namespace) -> None:
    scan_dir = Path(args.scan_dir)
    out_path = Path(args.out) if args.out else None
    pdf_path = build_pdf_from_scan(scan_dir, out_path=out_path, layout=args.layout)
    print(f"Wrote searchable PDF: {pdf_path}")


def cmd_refine(args: argparse.Namespace) -> None:
    scan_dir = Path(args.scan_dir)
    verifier = _make_llm(args.llm_model, args.llm_base_url)
    esc_model = _default_escalate_model(getattr(verifier, "model", None), args.escalate_model)
    escalator = _make_llm(esc_model, args.llm_base_url) if esc_model else None
    print(
        f"Refining {scan_dir} with {verifier.name}"
        + (f" (escalating problems to {escalator.name})" if escalator else "")
        + f" using {args.workers} worker(s)..."
    )
    t0 = time.monotonic()
    pdf_layout = None if args.no_pdf else args.pdf_layout
    records, stats = refine_scan(scan_dir, verifier, escalator=escalator, workers=args.workers, pdf_layout=pdf_layout)
    dt = time.monotonic() - t0
    print(
        f"Done in {dt:.1f}s: {stats['total']} captures "
        f"({stats['refined']} refined, {stats['escalated']} escalated, {stats['flagged']} flagged)."
    )
    for r in records:
        if r.needs_attention:
            print(f"  capture {r.index} ({r.image_path.name}): {'; '.join(r.issues)}")


def cmd_library(args: argparse.Namespace) -> None:
    lib_path = Path(args.library)
    if not lib_path.exists():
        print(f"No book library yet at {lib_path} (run `pageturn scan --identify` to start tracking books).")
        return
    lib = BookLibrary(lib_path)
    try:
        books = lib.list_books()
    finally:
        lib.close()
    if not books:
        print(f"Book library {lib_path} is empty.")
        return
    for b in books:
        done = sum(1 for v in b.checklist.values() if v == "done")
        total = len(b.checklist) or 6
        isbn = f" | ISBN {b.isbn[0]}" if b.isbn else ""
        pages = f" | pages: {b.scanned_pages}" if b.scanned_pages else ""
        print(
            f"#{b.id}: {b.display_title}{isbn}  "
            f"[checklist {done}/{total}, {b.body_captures} body captures, {b.capture_count} total{pages}]  ({b.scan_dir})"
        )


def cmd_bench(args: argparse.Namespace) -> None:
    images = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        sys.exit(f"No images in {args.folder}")
    backends = [_make_backend(kind, args) for kind in args.engine]
    results: dict[str, list] = {b.name: [] for b in backends}
    for image in images:
        row = [image.name]
        for b in backends:
            start = time.monotonic()
            result = b.read(image)
            row.append(f"{b.name}: {time.monotonic() - start:.2f}s, {len(result.full_text.split())} words"
                       + ("" if result.legible else " [flagged]"))
            results[b.name].append(result)
        if len(backends) == 2:
            a, b = (results[x.name][-1] for x in backends)
            row.append(f"agreement {agreement(a, b):.3f}")
        print("  |  ".join(row))


def main() -> None:
    parser = argparse.ArgumentParser(prog="pageturn", description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")

    scan = sub.add_parser("scan", help="watch the camera and OCR each page as it is turned")
    scan.add_argument("--source", default="0", help="camera index, or a video file to replay")
    scan.add_argument("--resolution", type=_parse_size, default=(3264, 2448), help="requested WxH (default 3264x2448)")
    scan.add_argument("--fps", type=int, default=30)
    scan.add_argument("--out", help="output folder (default scans/<timestamp>)")
    scan.add_argument("--engine", choices=["vision", "llm"], default="vision")
    scan.add_argument(
        "--second-opinion",
        choices=["compare", "escalate", "refine"],
        help="LLM pass: compare on every page, escalate flagged pages, or refine every page + escalate problems",
    )
    scan.add_argument("--workers", type=int, default=2, help="background OCR worker threads")
    scan.add_argument("--roi", type=_parse_roi, help="x,y,w,h fractions: the area used to judge stillness and focus")
    scan.add_argument("--crop", action="store_true", help="also crop saved images to --roi")
    scan.add_argument("--rotate", choices=["auto", "0", "90", "180", "270"], default="auto",
                      help="rotate preview and captures clockwise (default: auto-detect from text)")
    scan.add_argument("--hand-guard", choices=["on", "off"], default="on",
                      help="block capture when a hand is detected over the page (macOS Apple Vision; toggle with 'h')")
    scan.add_argument("--identify", action="store_true",
                      help="recognize known books via SQLite library or show checklist (covers, spine, title, copyright, TOC)")
    scan.add_argument("--library", help="SQLite library path (default <out_dir>/../library.sqlite)")
    scan.add_argument("--no-library", action="store_true", help="disable SQLite book recognition/tracking in --identify mode")
    scan.add_argument("--pdf-layout", choices=["page", "spread"], default="page",
                      help="searchable PDF layout: split spreads into portrait pages (default) or keep full spreads")
    scan.add_argument("--no-pdf", action="store_true", help="skip generating book.pdf on shutdown")
    scan.add_argument("--windowed", action="store_true", help="start in a resizable window instead of fullscreen")
    scan.add_argument("--no-window", action="store_true")
    scan.add_argument("--no-sound", action="store_true")
    scan.add_argument("--no-speech", action="store_true")
    scan.add_argument("--debug", action="store_true", help="show motion/focus numbers on screen")
    scan.add_argument("--trace", help="write per-frame metrics to this CSV for tuning")
    scan.add_argument("--idle-exit", type=float, default=0.0, help="stop after this many seconds with no new page")
    scan.add_argument("--fast", action="store_true", help="with a video file: do not pace to real time")
    _add_ocr_args(scan)
    scan.set_defaults(func=cmd_scan)

    cams = sub.add_parser("cameras", help="list cameras")
    cams.set_defaults(func=cmd_cameras)

    pdf = sub.add_parser("pdf", help="build a searchable PDF from an existing scan folder")
    pdf.add_argument("scan_dir", help="path to a scan output directory (containing pages/)")
    pdf.add_argument("--layout", choices=["page", "spread"], default="page")
    pdf.add_argument("--out", help="output PDF path (default <scan_dir>/book.pdf)")
    pdf.set_defaults(func=cmd_pdf)

    refine = sub.add_parser("refine", help="refine an existing scan with a vision LLM + selective escalation")
    refine.add_argument("scan_dir", help="path to a scan output directory (containing pages/)")
    refine.add_argument("--workers", type=int, default=4, help="parallel cloud refinement workers (default 4)")
    refine.add_argument("--pdf-layout", choices=["page", "spread"], default="page")
    refine.add_argument("--no-pdf", action="store_true", help="do not rebuild book.pdf after refining")
    _add_ocr_args(refine)
    refine.set_defaults(func=cmd_refine)

    lib = sub.add_parser("library", help="list books tracked in the local SQLite library")
    lib.add_argument("--library", default="scans/library.sqlite", help="path to library.sqlite")
    lib.set_defaults(func=cmd_library)

    bench = sub.add_parser("bench", help="time OCR engines on a folder of page images")
    bench.add_argument("folder")
    bench.add_argument("--engine", action="append", choices=["vision", "llm"], required=True)
    _add_ocr_args(bench)
    bench.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    args.func(args)
