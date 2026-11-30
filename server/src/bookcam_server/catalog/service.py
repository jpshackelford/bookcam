"""Identify a book in public catalogs and find digitized copies of its text."""

import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

import httpx

from . import archive, hathitrust, loc, openlibrary
from .matching import merge_editions, rank
from .normalize import normalize_isbn, normalize_lccn
from .records import Basis, BookQuery, BookText, Edition, Possession, TextSource, TextUnavailable

USER_AGENT = "bookcam/0.1 (+https://github.com/jpshackelford/bookcam)"
T = TypeVar("T")


@dataclass
class Results(Generic[T]):
    items: list[T]
    errors: dict[str, str] = field(default_factory=dict)


def new_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(30.0, connect=15.0),
        follow_redirects=True,
        transport=transport or httpx.AsyncHTTPTransport(retries=2),
    )


async def _gather(calls: dict[str, Awaitable[list[T]]]) -> Results[T]:
    """Run source calls concurrently; a source that fails over HTTP is reported, not raised."""
    outcomes = await asyncio.gather(*calls.values(), return_exceptions=True)
    results: Results[T] = Results(items=[])
    for name, outcome in zip(calls, outcomes, strict=True):
        if isinstance(outcome, httpx.HTTPError):
            results.errors[name] = f"{type(outcome).__name__}: {outcome}"
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            results.items.extend(outcome)
    return results


def prepare(query: BookQuery) -> BookQuery:
    isbns = [i for i in (normalize_isbn(v) for v in query.isbns) if i]
    lccn = normalize_lccn(query.lccn) if query.lccn else None
    return replace(query, isbns=list(dict.fromkeys(isbns)), lccn=lccn)


async def lookup(client: httpx.AsyncClient, query: BookQuery, limit: int = 10) -> Results[Edition]:
    """Catalog records for the book, best match first. Library of Congress wins merge conflicts."""
    query = prepare(query)
    found = await _gather(
        {
            "loc": loc.search(client, query, limit),
            "openlibrary": openlibrary.search(client, query, limit),
        }
    )
    found.items = rank(query, merge_editions(found.items))[:limit]
    return found


def _text_order(edition: Edition, source: TextSource) -> tuple[int, int, int]:
    access = {"full": 0, "view_only": 1, "unverified": 2, "restricted": 3}[source.access]
    match = 0 if source.match == "edition" else 1
    gap = abs(source.year - edition.year) if source.year and edition.year else 9999
    return access, match, gap


async def find_texts(client: httpx.AsyncClient, edition: Edition) -> Results[TextSource]:
    """Digitized copies: downloadable ones first, then this edition before others, then by year."""
    found = await _gather(
        {
            "internet_archive": archive.find_sources(client, edition),
            "hathitrust": hathitrust.find_sources(client, edition),
        }
    )
    found.items.sort(key=lambda s: _text_order(edition, s))
    return found


async def fetch_text(
    client: httpx.AsyncClient, source: TextSource, possession: Possession | None = None
) -> BookText:
    """Download a source's text. A source that may be in copyright needs proof of possession."""
    basis: Basis
    if source.access == "full":
        basis = "public_domain"
    elif source.access == "unverified" and possession is not None:
        basis = "possession"
    elif source.access == "unverified":
        raise TextUnavailable(f"{source.id} may be in copyright and needs proof of possession")
    else:
        raise TextUnavailable(f"{source.id} is {source.access.replace('_', '-')}: {source.url}")
    if source.provider != "internet_archive":
        raise TextUnavailable(f"{source.provider} text cannot be downloaded: {source.url}")
    pages = await archive.fetch_pages(client, source)
    return BookText(source, pages, basis, possession if basis == "possession" else None)
