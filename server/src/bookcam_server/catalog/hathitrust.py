"""HathiTrust Bibliographic API: research-library scans of an edition and their rights status.

HathiTrust allows reading full-view volumes online but asks that bulk text be requested as a
dataset, so these sources are links only (`access="view_only"`) and are never downloaded.
"""

import httpx

from .normalize import first_year
from .records import Edition, TextSource

BRIEF_URL = "https://catalog.hathitrust.org/api/volumes/brief/json/{ids}"


async def find_sources(client: httpx.AsyncClient, edition: Edition) -> list[TextSource]:
    ids = (
        [f"lccn:{i}" for i in edition.lccns]
        + [f"oclc:{i}" for i in edition.oclcs]
        + [f"isbn:{i}" for i in edition.isbns]
    )
    if not ids:
        return []
    response = await client.get(BRIEF_URL.format(ids="|".join(ids[:20])))
    response.raise_for_status()

    sources: dict[str, TextSource] = {}
    for result in response.json().values():
        records = result.get("records") or {}
        for item in result.get("items") or []:
            if item.get("usRightsString") != "Full view" or item["htid"] in sources:
                continue
            record = records.get(item.get("fromRecord"), {})
            sources[item["htid"]] = TextSource(
                provider="hathitrust",
                id=item["htid"],
                url=item["itemURL"],
                title=(record.get("titles") or [""])[0],
                year=first_year(" ".join(record.get("publishDates") or [])),
                publisher=None,
                access="view_only",
                match="edition",
            )
    return list(sources.values())
