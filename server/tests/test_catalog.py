"""Catalog lookup and online text discovery, replayed from recorded real service responses."""

from datetime import date

import httpx
import pytest

from bookcam_server.catalog import (
    BookQuery,
    Edition,
    TextUnavailable,
    fetch_text,
    find_texts,
    lookup,
    new_client,
)
from bookcam_server.catalog.archive import public_domain_in_us, source_for
from bookcam_server.catalog.matching import extent_pages, merge_editions, rank
from bookcam_server.catalog.normalize import (
    isbn_variants,
    normalize_isbn,
    normalize_lccn,
    normalize_title,
    surname,
)

from .catalog_replay import ReplayTransport

CALL_OF_THE_WILD = BookQuery(
    title="The Call of the Wild",
    authors=["Jack London"],
    publisher="New York: The Macmillan Company",
    year=1903,
    last_page=231,
)


@pytest.fixture
async def client():
    async with new_client(transport=ReplayTransport()) as c:
        yield c


def test_identifiers_normalize_as_printed_in_books():
    assert normalize_lccn("03-8560") == "03008560"
    assert normalize_lccn("sn 85-1234") == "sn85001234"
    assert normalize_lccn("2009008593") == "2009008593"
    assert normalize_lccn("2009008593/rev") == "2009008593"
    assert normalize_lccn("94-12345") == "94012345"
    assert normalize_lccn("ISBN 12") is None
    assert normalize_isbn("0-262-03384-4") == "9780262033848"
    assert normalize_isbn("978-0-262-03384-8") == "9780262033848"
    assert isbn_variants("9780262033848") == ["9780262033848", "0262033844"]
    assert isbn_variants("9780306406157") == ["9780306406157", "0306406152"]


def test_names_titles_and_extents():
    assert surname("London, Jack, 1876-1916") == "london"
    assert surname("Jack London") == "london"
    assert normalize_title("The Call of the Wild.") == "call of the wild"
    assert extent_pages("3 p.l., 11-202 p. ; 19 cm.") == 202
    assert extent_pages("2 p.l., 9-231 p. incl. col. illus.") == 231
    assert extent_pages("xix, 1292 p. : ill. ; 24 cm.") == 1292
    assert extent_pages("1 v. (unpaged)") is None


def test_us_public_domain_cutoff_moves_each_january():
    assert public_domain_in_us(1930, today=date(2026, 1, 1))
    assert not public_domain_in_us(1931, today=date(2026, 12, 31))
    assert public_domain_in_us(1931, today=date(2027, 1, 1))
    assert not public_domain_in_us(None)


def test_records_sharing_any_identifier_merge_and_first_source_wins():
    loc = Edition(
        title="Call of the wild", authors=["London, Jack"], lccns=["03016822"], sources={"loc": "a"}
    )
    ol = Edition(
        title="The Call of the Wild",
        authors=["Jack London", "Philip R. Goodwin"],
        lccns=["03016822"],
        oclcs=["28228581"],
        covers=["c.jpg"],
        sources={"openlibrary": "b"},
    )
    hathi = Edition(title="call of the wild", oclcs=["28228581"], ia_ids=["x"])
    other = Edition(title="White Fang", lccns=["06000001"])

    merged = merge_editions([loc, other, ol, hathi])

    assert [e.title for e in merged] == ["Call of the wild", "White Fang"]
    assert merged[0].authors == ["London, Jack", "Philip R. Goodwin"]
    assert merged[0].oclcs == ["28228581"]
    assert merged[0].covers == ["c.jpg"] and merged[0].ia_ids == ["x"]
    assert merged[0].sources == {"loc": "a", "openlibrary": "b"}


def test_ranking_prefers_publisher_year_and_page_count_of_the_copy_in_hand():
    query = BookQuery(title="Call of the Wild", authors=["Jack London"], year=1903, last_page=231)
    reprint = Edition(title="The call of the wild", authors=["London, Jack"], year=1915)
    short = Edition(
        title="The call of the wild", authors=["London, Jack"], year=1903, extent="11-202 p."
    )
    match = Edition(
        title="The call of the wild", authors=["London, Jack"], year=1903, extent="9-231 p."
    )
    wrong_author = Edition(title="The call of the wild", authors=["Smith, Ann"], year=1903)

    ranked = rank(query, [reprint, short, wrong_author, match])

    assert ranked[0] is match
    assert ranked[-1] in (reprint, wrong_author)
    assert match.score > short.score > reprint.score
    assert "231 pages vs 231" in match.reasons


async def test_pre_isbn_book_is_found_by_title_author_year_and_page_count(client):
    found = await lookup(client, CALL_OF_THE_WILD)

    assert found.errors == {}
    best = found.items[0]
    assert best.lccns == ["03016822"]
    assert best.year == 1903 and "Macmillan" in best.publisher
    assert best.lcc[0].startswith("PZ3.L846")
    assert "9-231 p." in best.extent
    assert best.sources["loc"] == "https://lccn.loc.gov/03016822"


async def test_public_domain_scan_of_the_same_edition_comes_first_with_page_numbers(client):
    best = (await lookup(client, CALL_OF_THE_WILD)).items[0]

    texts = await find_texts(client, best)

    first = texts.items[0]
    assert (first.provider, first.id, first.access, first.match) == (
        "internet_archive",
        "callofwild00lond_3",
        "full",
        "edition",
    )
    assert any(t.provider == "hathitrust" and t.access == "view_only" for t in texts.items)

    book = await fetch_text(client, first)

    page_114 = next(p for p in book.pages if p.page == "114")
    # The frontispiece caption reads 'See page 114.' and quotes this passage.
    assert "gleaming" in page_114.text
    assert sum(1 for p in book.pages if p.page) > 150


async def test_modern_book_by_isbn_merges_library_of_congress_and_open_library(client):
    found = await lookup(client, BookQuery(isbns=["0-262-03384-4"]))

    best = found.items[0]
    assert best.score == 1.0 and best.reasons == ["same ISBN"]
    assert best.lccns == ["2009008593"]
    assert best.lcc == ["QA76.6 .C662 2009"]
    assert set(best.sources) == {"loc", "openlibrary"}
    assert best.covers and best.work_key


async def test_in_copyright_scans_are_never_fetched_without_explicit_permission(client):
    best = (await lookup(client, BookQuery(isbns=["9780262033848"]))).items[0]
    texts = (await find_texts(client, best)).items

    lending = next(t for t in texts if t.match == "edition")
    assert lending.access == "restricted"
    with pytest.raises(TextUnavailable):
        await fetch_text(client, lending, allow_unverified=True)

    uploads = [t for t in texts if t.access == "unverified"]
    assert uploads and not any(t.access == "full" for t in texts)
    with pytest.raises(TextUnavailable, match="may be in copyright"):
        await fetch_text(client, uploads[0])


async def test_restricted_item_fetched_by_identifier_is_refused(client):
    source = await source_for(client, "introductiontoal0000unse_t3a6")

    assert source.access == "restricted"
    with pytest.raises(TextUnavailable):
        await fetch_text(client, source, allow_unverified=True)


async def test_a_failing_source_is_reported_and_the_others_still_answer():
    replay = ReplayTransport()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openlibrary.org":
            return httpx.Response(503, request=request)
        return await replay.handle_async_request(request)

    async with new_client(transport=httpx.MockTransport(handler)) as c:
        found = await lookup(c, CALL_OF_THE_WILD)

    assert "openlibrary" in found.errors and "503" in found.errors["openlibrary"]
    assert found.items[0].lccns == ["03016822"]
