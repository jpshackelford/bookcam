"""Merge records that describe the same edition, and score editions against what the book says."""

import re
from dataclasses import fields
from difflib import SequenceMatcher

from .normalize import normalize_title, publisher_tokens, surname
from .records import BookQuery, Edition

_MERGE_FIELDS = [f.name for f in fields(Edition) if f.name not in ("score", "reasons")]
_WEIGHTS = {"title": 0.45, "author": 0.25, "year": 0.2, "publisher": 0.1, "pages": 0.15}
# "11-202 p." or "xix, 1292 p." but not the preliminary leaves in "3 p.l."
_EXTENT_PAGES = re.compile(r"(?:\d+-)?(\d+)\s*p\.(?!\s*l)")


def extent_pages(extent: str | None) -> int | None:
    numbers = [int(n) for n in _EXTENT_PAGES.findall(extent or "")]
    return max(numbers) if numbers else None


def _keys(edition: Edition) -> set[str]:
    return (
        {f"lccn:{i}" for i in edition.lccns}
        | {f"oclc:{i}" for i in edition.oclcs}
        | {f"isbn:{i}" for i in edition.isbns}
    )


def _merge_into(target: Edition, other: Edition) -> None:
    for name in _MERGE_FIELDS:
        mine, theirs = getattr(target, name), getattr(other, name)
        if name == "authors":
            known = {surname(a) for a in mine}
            target.authors = mine + [a for a in theirs if surname(a) not in known]
        elif isinstance(mine, list):
            setattr(target, name, list(dict.fromkeys(mine + theirs)))
        elif isinstance(mine, dict):
            setattr(target, name, {**theirs, **mine})
        elif mine in (None, "") and theirs not in (None, ""):
            setattr(target, name, theirs)


def merge_editions(editions: list[Edition]) -> list[Edition]:
    """Combine records that share an LCCN, OCLC number or ISBN; earlier records win on conflicts."""
    merged: list[Edition] = []
    keys: list[set[str]] = []
    for edition in editions:
        k = _keys(edition)
        hits = [i for i, existing in enumerate(keys) if k & existing]
        if not hits:
            merged.append(edition)
            keys.append(k)
            continue
        first = hits[0]
        _merge_into(merged[first], edition)
        keys[first] |= k
        for i in reversed(hits[1:]):
            _merge_into(merged[first], merged.pop(i))
            keys[first] |= keys.pop(i)
    return merged


def _title_similarity(query: BookQuery, edition: Edition) -> float:
    q = normalize_title(query.title or "")
    q_full = normalize_title(f"{query.title} {query.subtitle or ''}")
    c = normalize_title(edition.title)
    c_full = normalize_title(f"{edition.title} {edition.subtitle or ''}")
    return max(SequenceMatcher(None, a, b).ratio() for a in (q, q_full) for b in (c, c_full))


def _year_similarity(year: int, candidate: int) -> float:
    gap = abs(year - candidate)
    return 1.0 if gap == 0 else 0.7 if gap == 1 else 0.3 if gap <= 5 else 0.0


def score(query: BookQuery, edition: Edition) -> tuple[float, list[str]]:
    """Score in [0, 1] with human-readable reasons; a shared identifier scores 1.

    Only fields the book itself shows are compared. A field the catalog record lacks counts as
    half a match, so a sparse record neither wins nor loses on what it does not say.
    """
    if set(query.isbns) & set(edition.isbns):
        return 1.0, ["same ISBN"]
    if query.lccn and query.lccn in edition.lccns:
        return 1.0, ["same LCCN"]

    parts: dict[str, float] = {}
    reasons = []
    if query.title:
        parts["title"] = _title_similarity(query, edition) if edition.title else 0.5
        reasons.append(f"title {parts['title']:.2f}")
    if query.authors:
        parts["author"] = 0.5
        if edition.authors:
            wanted = {surname(a) for a in query.authors}
            parts["author"] = 1.0 if wanted & {surname(a) for a in edition.authors} else 0.0
            reasons.append("author matches" if parts["author"] else "author differs")
    if query.year:
        parts["year"] = _year_similarity(query.year, edition.year) if edition.year else 0.5
        reasons.append(f"year {edition.year or '?'} vs {query.year}")
    if query.publisher:
        parts["publisher"] = 0.5
        wanted = publisher_tokens(query.publisher)
        if edition.publisher and wanted:
            found = publisher_tokens(edition.publisher)
            parts["publisher"] = len(wanted & found) / len(wanted)
            reasons.append(f"publisher {parts['publisher']:.2f}")
    if query.last_page:
        parts["pages"] = 0.5
        pages = extent_pages(edition.extent)
        if pages:
            gap = abs(pages - query.last_page) / pages
            parts["pages"] = 1.0 if gap <= 0.02 else 0.5 if gap <= 0.08 else 0.0
            reasons.append(f"{pages} pages vs {query.last_page}")
    if not parts:
        return 0.0, ["nothing to compare"]
    total = sum(_WEIGHTS[k] * v for k, v in parts.items()) / sum(_WEIGHTS[k] for k in parts)
    return round(total, 3), reasons


def rank(query: BookQuery, editions: list[Edition]) -> list[Edition]:
    for edition in editions:
        edition.score, edition.reasons = score(query, edition)
    return sorted(editions, key=lambda e: e.score, reverse=True)
