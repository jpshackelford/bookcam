import argparse
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from .cues import Cues
from .detector import DetectorConfig
from .ocr import OcrBackend
from .pdf import build_pdf_from_scan
from .pipeline import Pipeline, agreement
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


def _llm_key(args: argparse.Namespace) -> str:
    return os.environ.get("PAGETURN_LLM_API_KEY", "not-needed-for-local-servers" if args.llm_base_url else "")


def _make_backend(kind: str, args: argparse.Namespace) -> OcrBackend:
    if kind == "vision":
        from .ocr.vision import AppleVisionOcr

        return AppleVisionOcr()
    if kind == "llm":
        from .ocr.llm import LlmOcr

        key = _llm_key(args)
        if not key:
            sys.exit("Set PAGETURN_LLM_API_KEY (or use --llm-base-url for a local server).")
        if not args.llm_model:
            sys.exit("--llm-model is required for the llm backend.")
        return LlmOcr(args.llm_model, args.llm_base_url, key)
    raise ValueError(kind)


def _add_ocr_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm-model", help="model name for the OpenAI-compatible backend")
    p.add_argument("--llm-base-url", help="endpoint; omit for the OpenAI API, or point at a local server")


def cmd_scan(args: argparse.Namespace) -> None:
    out_dir = Path(args.out or Path("scans") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    primary = _make_backend(args.engine, args)
    if hasattr(primary, "warm_up"):
        threading.Thread(target=primary.warm_up, name="ocr-warmup", daemon=True).start()
    verifier = _make_backend("llm", args) if args.second_opinion else None
    metadata_llm = None
    if args.identify and args.llm_model:
        key = _llm_key(args)
        if key:
            metadata_llm = (args.llm_model, args.llm_base_url, key)

    width, height = args.resolution
    source = open_source(args.source, width, height, args.fps, realtime=not args.fast)
    print(f"Source: {source.width}x{source.height} @ {source.fps:.0f} fps; engine: {primary.name}; output: {out_dir}")

    rotate = None if args.rotate == "auto" else int(args.rotate)
    if hasattr(primary, "cache_orientation"):
        primary.cache_orientation = False
    pdf_layout = None if args.no_pdf else args.pdf_layout
    pipeline = Pipeline(
        out_dir, primary, verifier, args.second_opinion or "compare", args.workers,
        pdf_layout=pdf_layout, metadata_llm=metadata_llm,
    )
    scanner = Scanner(
        source, pipeline, Cues(not args.no_sound, not args.no_speech),
        None if args.no_window else Window(), DetectorConfig(),
        roi=args.roi, crop=args.crop, debug=args.debug,
        trace_path=Path(args.trace) if args.trace else None, idle_exit_s=args.idle_exit,
        rotate=rotate, orientation_detector=getattr(primary, "detect_orientation", None),
        identify=args.identify,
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
    scan.add_argument("--second-opinion", choices=["compare", "escalate"],
                      help="also use the llm backend: compare on every page, or re-read only flagged pages")
    scan.add_argument("--workers", type=int, default=2, help="background OCR worker threads")
    scan.add_argument("--roi", type=_parse_roi, help="x,y,w,h fractions: the area used to judge stillness and focus")
    scan.add_argument("--crop", action="store_true", help="also crop saved images to --roi")
    scan.add_argument("--rotate", choices=["auto", "0", "90", "180", "270"], default="auto",
                      help="rotate preview and captures clockwise (default: auto-detect from text)")
    scan.add_argument("--identify", action="store_true",
                      help="capture front/back cover, spine, title, copyright, and TOC before body pages")
    scan.add_argument("--pdf-layout", choices=["page", "spread"], default="page",
                      help="searchable PDF layout: split spreads into portrait pages (default) or keep full spreads")
    scan.add_argument("--no-pdf", action="store_true", help="skip generating book.pdf on shutdown")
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

    bench = sub.add_parser("bench", help="time OCR engines on a folder of page images")
    bench.add_argument("folder")
    bench.add_argument("--engine", action="append", choices=["vision", "llm"], required=True)
    _add_ocr_args(bench)
    bench.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    args.func(args)
