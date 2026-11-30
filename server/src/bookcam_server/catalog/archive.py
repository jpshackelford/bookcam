"""Internet Archive: find scanned copies of a book and download their OCR text page by page."""

import gzip
import json
import re
from datetime import date
from typing import Any

import httpx

from .normalize import first_year, surname
from .records import Access, Edition, PageText, TextMatch, TextSource, TextUnavailable

SEARCH_URL = "https://archive.org/advancedsearch.php"
METADATA_URL = "https://archive.org/metadata/{id}"
DOWNLOAD_URL = "https://archive.org/download/{id}/{name}"
_FIELDS = ["identifier", "title", "date", "publisher", "access-restricted-item"]


def _term(text: str) -> str:
    return " ".join(re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', " ", text).split())


def _any_of(field: str, values: list[str]) -> str:
    """Exact identifiers, quoted so hyphens in Internet Archive identifiers are not operators."""
    terms = [re.sub(r"[^\w.-]", "", v) for v in values]
    return f"{field}:(" + " OR ".join(f'"{t}"' for t in terms if t) + ")"


async def _search(client: httpx.AsyncClient, q: str, rows: int) -> list[dict[str, Any]]:
    params = [("q", f"mediatype:texts AND ({q})"), ("rows", str(rows)), ("output", "json")]
    params += [("fl[]", f) for f in _FIELDS] + [("sort[]", "date asc")]
    response = await client.get(SEARCH_URL, params=params)
    response.raise_for_status()
    return response.json()["response"]["docs"]


def public_domain_in_us(year: int | None, today: date | None = None) -> bool:
    """US copyright on a work published before 1978 ends after 95 years, on January 1."""
    return year is not None and year <= (today or date.today()).year - 96


def _source(doc: dict[str, Any], match: TextMatch) -> TextSource:
    publisher = doc.get("publisher")
    if isinstance(publisher, list):
        publisher = publisher[0] if publisher else None
    year = first_year(doc.get("date"))
    access: Access = "full" if public_domain_in_us(year) else "unverified"
    if str(doc.get("access-restricted-item", "")).lower() == "true":
        access = "restricted"
    return TextSource(
        provider="internet_archive",
        id=doc["identifier"],
        url=f"https://archive.org/details/{doc['identifier']}",
        title=doc.get("title") or "",
        year=year,
        publisher=publisher,
        access=access,
        match=match,
    )


async def find_sources(
    client: httpx.AsyncClient, edition: Edition, rows: int = 20
) -> list[TextSource]:
    """Scans of this edition (shared identifiers), then public scans of other editions."""
    id_clauses = []
    if edition.ia_ids:
        id_clauses.append(_any_of("identifier", edition.ia_ids))
    if edition.lccns:
        id_clauses.append(_any_of("lccn", edition.lccns))
    if edition.oclcs:
        id_clauses.append(_any_of("oclc-id", edition.oclcs))
    if edition.isbns:
        id_clauses.append(_any_of("isbn", edition.isbns))

    sources: dict[str, TextSource] = {}
    if id_clauses:
        for doc in await _search(client, " OR ".join(id_clauses), rows):
            sources[doc["identifier"]] = _source(doc, "edition")

    if edition.title:
        q = f'title:("{_term(edition.title)}")'
        if edition.authors:
            q += f" AND creator:({_term(surname(edition.authors[0]))})"
        # Lending-only scans of other editions offer no text, so leave them out.
        q += " AND NOT access-restricted-item:true"
        for doc in await _search(client, q, rows):
            sources.setdefault(doc["identifier"], _source(doc, "work"))
    return list(sources.values())


async def source_for(client: httpx.AsyncClient, identifier: str) -> TextSource | None:
    docs = await _search(client, _any_of("identifier", [identifier]), 1)
    return _source(docs[0], "work") if docs else None


async def _download(client: httpx.AsyncClient, identifier: str, name: str) -> bytes:
    response = await client.get(DOWNLOAD_URL.format(id=identifier, name=name))
    response.raise_for_status()
    body = response.content
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


async def fetch_pages(client: httpx.AsyncClient, source: TextSource) -> list[PageText]:
    """Download OCR text, split into leaves with printed page numbers when the item has them."""
    response = await client.get(METADATA_URL.format(id=source.id))
    response.raise_for_status()
    item = response.json()
    if str(item.get("metadata", {}).get("access-restricted-item", "")).lower() == "true":
        raise TextUnavailable(f"{source.id} is lending-only on the Internet Archive")

    by_format = {}
    for f in item.get("files", []):
        if str(f.get("private", "")).lower() != "true":
            by_format.setdefault(f.get("format"), f["name"])

    search_text, page_index = by_format.get("OCR Search Text"), by_format.get("OCR Page Index")
    if search_text and page_index:
        text = (await _download(client, source.id, search_text)).decode("utf-8")
        index = json.loads(await _download(client, source.id, page_index))
        numbers: dict[int, str] = {}
        if by_format.get("Page Numbers JSON"):
            raw = json.loads(await _download(client, source.id, by_format["Page Numbers JSON"]))
            # Leaf numbers here count scan images from 0, the same order as the page index.
            numbers = {p["leafNum"]: p["pageNumber"] for p in raw["pages"] if p.get("pageNumber")}
        return [
            PageText(leaf=leaf, page=numbers.get(leaf), text=text[start:end].strip())
            for leaf, (start, end, *_) in enumerate(index)
        ]

    if by_format.get("DjVuTXT"):
        text = (await _download(client, source.id, by_format["DjVuTXT"])).decode("utf-8")
        return [PageText(leaf=None, page=None, text=text.strip())]

    raise TextUnavailable(f"{source.id} has no OCR text on the Internet Archive")
