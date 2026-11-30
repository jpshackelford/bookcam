"""Command line for trying catalog lookups by hand.

    python -m bookcam_server.catalog lookup --title "The call of the wild" --author London \
        --year 1903 --last-page 231
    python -m bookcam_server.catalog lookup --metadata scans/20260101-120000/metadata.json --texts
    python -m bookcam_server.catalog fetch callofwild00lond_3 --out /tmp/call-of-the-wild
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import BookQuery, TextUnavailable, archive, fetch_text, find_texts, lookup, new_client
from .records import Edition


def _query(args: argparse.Namespace) -> BookQuery:
    query = BookQuery()
    if args.metadata:
        data = json.loads(Path(args.metadata).read_text())
        query = BookQuery(
            title=data.get("title"),
            subtitle=data.get("subtitle"),
            authors=list(data.get("authors") or []),
            publisher=data.get("publisher"),
            year=data.get("year"),
            isbns=list(data.get("isbn") or []),
            lccn=data.get("lccn"),
        )
    return BookQuery(
        title=args.title or query.title,
        subtitle=args.subtitle or query.subtitle,
        authors=args.author or query.authors,
        publisher=args.publisher or query.publisher,
        year=args.year or query.year,
        isbns=args.isbn or query.isbns,
        lccn=args.lccn or query.lccn,
        last_page=args.last_page,
    )


def _print_edition(rank: int, e: Edition) -> None:
    print(f"{rank}. [{e.score:.2f}] {e.title}" + (f": {e.subtitle}" if e.subtitle else ""))
    print(f"   {'; '.join(e.authors)} | {e.publisher or '?'}, {', '.join(e.places)} {e.year or ''}")
    ids = {"LCCN": e.lccns, "OCLC": e.oclcs[:3], "ISBN": e.isbns, "LCC": e.lcc[:1]}
    print("   " + " | ".join(f"{k} {', '.join(v)}" for k, v in ids.items() if v))
    if e.extent:
        print(f"   {e.extent}")
    print(f"   why: {', '.join(e.reasons)} | sources: {', '.join(e.sources.values())}")


async def _lookup(args: argparse.Namespace) -> int:
    async with new_client() as client:
        found = await lookup(client, _query(args), limit=args.limit)
        texts = await find_texts(client, found.items[0]) if args.texts and found.items else None
    if args.json:
        out = {"editions": [e.to_dict() for e in found.items], "errors": found.errors}
        if texts:
            out["texts"] = [t.to_dict() for t in texts.items]
            out["errors"] |= texts.errors
        print(json.dumps(out, indent=2))
        return 0
    for name, error in found.errors.items():
        print(f"! {name}: {error}", file=sys.stderr)
    for i, edition in enumerate(found.items, 1):
        _print_edition(i, edition)
    if texts:
        print("\nTexts for match 1:")
        for name, error in texts.errors.items():
            print(f"! {name}: {error}", file=sys.stderr)
        for t in texts.items:
            print(f"  {t.access:10} {t.match:7} {t.year or '????'} {t.url}  {t.publisher or ''}")
    return 0 if found.items else 1


async def _fetch(args: argparse.Namespace) -> int:
    async with new_client() as client:
        source = await archive.source_for(client, args.identifier)
        if source is None:
            print(f"{args.identifier} not found on the Internet Archive", file=sys.stderr)
            return 1
        try:
            book = await fetch_text(client, source, allow_unverified=args.allow_unverified)
        except TextUnavailable as e:
            print(e, file=sys.stderr)
            return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pages.jsonl").open("w") as f:
        for page in book.pages:
            f.write(json.dumps(asdict(page)) + "\n")
    (out / "text.txt").write_text(book.text)
    numbered = sum(1 for p in book.pages if p.page)
    print(f"{len(book.pages)} leaves, {numbered} with printed page numbers -> {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bookcam_server.catalog")
    sub = parser.add_subparsers(dest="command", required=True)

    find = sub.add_parser("lookup", help="find catalog records for a book")
    find.add_argument("--metadata", help="pageturn metadata.json to start from")
    find.add_argument("--title")
    find.add_argument("--subtitle")
    find.add_argument("--author", action="append")
    find.add_argument("--publisher")
    find.add_argument("--year", type=int)
    find.add_argument("--isbn", action="append")
    find.add_argument("--lccn")
    find.add_argument("--last-page", type=int, help="number on the last numbered page")
    find.add_argument("--limit", type=int, default=5)
    find.add_argument("--texts", action="store_true", help="also find online texts for match 1")
    find.add_argument("--json", action="store_true")

    fetch = sub.add_parser("fetch", help="download an Internet Archive item's OCR text")
    fetch.add_argument("identifier")
    fetch.add_argument("--out", required=True)
    fetch.add_argument(
        "--allow-unverified", action="store_true", help="fetch even if it may be in copyright"
    )

    args = parser.parse_args()
    return asyncio.run(_lookup(args) if args.command == "lookup" else _fetch(args))


if __name__ == "__main__":
    sys.exit(main())
