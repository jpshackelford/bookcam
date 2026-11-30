"""Open Library search: works grouped with their best-matching edition, plus covers and scans."""

from typing import Any

import httpx

from .normalize import first_year, isbn_variants, normalize_isbn, normalize_lccn, surname
from .records import BookQuery, Edition

SEARCH_URL = "https://openlibrary.org/search.json"
_EDITION_FIELDS = (
    "key title subtitle publisher publish_date publish_place lccn oclc isbn ia cover_i"
).split()
FIELDS = ",".join(
    ["key", "title", "author_name", "first_publish_year", "subject", "editions"]
    + [f"editions.{f}" for f in _EDITION_FIELDS]
)


def _quote(text: str) -> str:
    return '"' + text.replace("\\", " ").replace('"', " ").strip() + '"'


def build_queries(query: BookQuery) -> list[str]:
    queries = []
    if query.isbns:
        isbns = [v for i in query.isbns for v in isbn_variants(i)]
        queries.append("isbn:(" + " OR ".join(isbns) + ")")
    if query.lccn:
        queries.append(f"lccn:{query.lccn}")
    if query.title:
        base = f"title:{_quote(query.title)}"
        if query.authors:
            base += f" author:{_quote(surname(query.authors[0]))}"
        if query.year:
            queries.append(f"{base} publish_year:{query.year}")
        queries.append(base)
    return queries


def parse_doc(doc: dict[str, Any]) -> Edition:
    editions = (doc.get("editions") or {}).get("docs") or [{}]
    ed = editions[0]
    publishers = ed.get("publisher") or []
    cover = ed.get("cover_i")
    isbns = [i for i in (normalize_isbn(v) for v in ed.get("isbn") or []) if i]
    sources = {}
    if ed.get("key"):
        sources["openlibrary"] = f"https://openlibrary.org{ed['key']}"
    return Edition(
        title=ed.get("title") or doc.get("title") or "",
        subtitle=ed.get("subtitle"),
        authors=list(doc.get("author_name") or []),
        publisher=publishers[0] if publishers else None,
        places=list(ed.get("publish_place") or []),
        year=first_year(" ".join(ed.get("publish_date") or [])),
        isbns=list(dict.fromkeys(isbns)),
        lccns=[i for i in (normalize_lccn(v) for v in ed.get("lccn") or []) if i],
        oclcs=list(ed.get("oclc") or []),
        subjects=list(doc.get("subject") or [])[:20],
        covers=[f"https://covers.openlibrary.org/b/id/{cover}-L.jpg"] if cover else [],
        ia_ids=list(ed.get("ia") or []),
        work_key=doc.get("key"),
        first_publish_year=doc.get("first_publish_year"),
        sources=sources,
    )


async def search(client: httpx.AsyncClient, query: BookQuery, limit: int = 10) -> list[Edition]:
    for q in build_queries(query):
        response = await client.get(SEARCH_URL, params={"q": q, "fields": FIELDS, "limit": limit})
        response.raise_for_status()
        docs = response.json().get("docs") or []
        if docs:
            return [parse_doc(d) for d in docs]
    return []
