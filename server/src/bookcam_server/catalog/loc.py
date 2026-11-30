"""Library of Congress catalog search over SRU, returning MODS records."""

import re
import xml.etree.ElementTree as ET

import httpx

from .normalize import first_year, isbn_variants, normalize_isbn, normalize_lccn, surname
from .records import BookQuery, Edition

SRU_URL = "https://lx2.loc.gov/sru/voyager"
_NS = {"zs": "http://www.loc.gov/zing/srw/", "m": "http://www.loc.gov/mods/v3"}
_AUTHOR_ROLES = {"author", "aut", "creator", "cre"}


def _cql_term(text: str) -> str:
    return re.sub(r'["\\*?^=<>()/]', " ", text).strip()


def build_queries(query: BookQuery) -> list[str]:
    """CQL queries to try in order; the first one with results wins."""
    queries = []
    if query.isbns:
        isbns = [v for i in query.isbns for v in isbn_variants(i)]
        queries.append(" or ".join(f"bath.isbn={i}" for i in isbns))
    if query.lccn:
        queries.append(f"bath.lccn={query.lccn}")
    if query.title:
        base = f'dc.title="{_cql_term(query.title)}"'
        if query.authors:
            base += f' and dc.creator="{_cql_term(surname(query.authors[0]))}"'
        if query.year:
            queries.append(f"{base} and dc.date={query.year}")
        queries.append(base)
    return queries


def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _strip_trailing(text: str) -> str:
    return text.strip().rstrip(" ,;:/.").strip()


def _authors(mods: ET.Element) -> list[str]:
    names = []
    for name in mods.findall("m:name", _NS):
        roles = {_text(r).lower().rstrip(".") for r in name.findall("m:role/m:roleTerm", _NS)}
        if roles and not roles & _AUTHOR_ROLES:
            continue
        parts = [_text(p) for p in name.findall("m:namePart", _NS) if p.get("type") != "date"]
        full = _strip_trailing(" ".join(p for p in parts if p))
        if full:
            names.append(full)
    return names


def parse_mods(mods: ET.Element) -> Edition:
    info = mods.find("m:titleInfo", _NS)
    title = _strip_trailing(
        _text(info.find("m:nonSort", _NS)) + " " + _text(info.find("m:title", _NS))
        if info is not None
        else ""
    )
    subtitle = _strip_trailing(_text(info.find("m:subTitle", _NS))) if info is not None else ""

    origin = mods.find("m:originInfo", _NS)
    publisher = places = year = edition = None
    if origin is not None:
        pub_el = origin.find("m:publisher", _NS)
        if pub_el is None:
            pub_el = origin.find("m:agent/m:namePart", _NS)
        publisher = _strip_trailing(_text(pub_el)) or None
        places = [
            _strip_trailing(_text(p))
            for p in origin.findall("m:place/m:placeTerm[@type='text']", _NS)
        ]
        dates = [_text(d) for d in origin.findall("m:dateIssued", _NS)]
        year = next((y for y in map(first_year, dates) if y), None)
        edition = _strip_trailing(_text(origin.find("m:edition", _NS))) or None

    def identifiers(kind: str) -> list[str]:
        return [_text(i) for i in mods.findall(f"m:identifier[@type='{kind}']", _NS)]

    isbns = [i for i in (normalize_isbn(v.split(" ")[0]) for v in identifiers("isbn")) if i]
    lccns = [i for i in (normalize_lccn(v) for v in identifiers("lccn")) if i]
    oclcs = [re.sub(r"\D", "", v) for v in identifiers("oclc") if re.search(r"\d", v)]
    subjects = []
    for subject in mods.findall("m:subject", _NS):
        terms = [_text(t) for t in subject if _text(t)]
        if terms:
            subjects.append(" -- ".join(terms))

    def classification(authority: str) -> list[str]:
        return [_text(c) for c in mods.findall(f"m:classification[@authority='{authority}']", _NS)]

    return Edition(
        title=title,
        subtitle=subtitle or None,
        authors=_authors(mods),
        publisher=publisher,
        places=[p for p in (places or []) if p],
        year=year,
        edition=edition,
        extent=_text(mods.find("m:physicalDescription/m:extent", _NS)) or None,
        isbns=list(dict.fromkeys(isbns)),
        lccns=lccns,
        oclcs=oclcs,
        lcc=classification("lcc"),
        ddc=classification("ddc"),
        subjects=subjects,
        sources={"loc": f"https://lccn.loc.gov/{lccns[0]}"} if lccns else {"loc": SRU_URL},
    )


def parse_response(xml: bytes) -> list[Edition]:
    root = ET.fromstring(xml)
    return [parse_mods(m) for m in root.iterfind(".//zs:recordData/m:mods", _NS)]


async def search(client: httpx.AsyncClient, query: BookQuery, limit: int = 10) -> list[Edition]:
    for cql in build_queries(query):
        params = {
            "version": "1.1",
            "operation": "searchRetrieve",
            "query": cql,
            "maximumRecords": str(limit),
            "recordSchema": "mods",
        }
        response = await client.get(SRU_URL, params=params)
        response.raise_for_status()
        editions = parse_response(response.content)
        if editions:
            return editions
    return []
