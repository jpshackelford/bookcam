"""Data types shared by the catalog sources, the matcher and the text fetcher."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Access = Literal["full", "view_only", "unverified", "restricted"]
"""full: public domain, downloadable. view_only: read online. unverified: downloadable but may be
in copyright, so never fetched automatically. restricted: lending-only, no text."""
TextMatch = Literal["edition", "work"]


@dataclass
class BookQuery:
    """What we know about a physical book, usually read from its title and copyright pages."""

    title: str | None = None
    subtitle: str | None = None
    authors: list[str] = field(default_factory=list)
    publisher: str | None = None
    year: int | None = None
    isbns: list[str] = field(default_factory=list)
    lccn: str | None = None
    last_page: int | None = None
    """Number printed on the last numbered page; tells apart printings of one title and year."""


@dataclass
class Edition:
    """One edition of a book, merged from the records of every source that describes it."""

    title: str
    subtitle: str | None = None
    authors: list[str] = field(default_factory=list)
    publisher: str | None = None
    places: list[str] = field(default_factory=list)
    year: int | None = None
    edition: str | None = None
    extent: str | None = None
    isbns: list[str] = field(default_factory=list)
    lccns: list[str] = field(default_factory=list)
    oclcs: list[str] = field(default_factory=list)
    lcc: list[str] = field(default_factory=list)
    ddc: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    covers: list[str] = field(default_factory=list)
    ia_ids: list[str] = field(default_factory=list)
    work_key: str | None = None
    first_publish_year: int | None = None
    sources: dict[str, str] = field(default_factory=dict)
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TextSource:
    """A digitized copy of a book that may provide its full text."""

    provider: str
    id: str
    url: str
    title: str
    year: int | None
    publisher: str | None
    access: Access
    match: TextMatch

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageText:
    """OCR text of one scanned leaf; `page` is the printed page number when the source knows it.

    `leaf` is None when the source only offers the whole book as one block of text.
    """

    leaf: int | None
    page: str | None
    text: str


@dataclass
class BookText:
    source: TextSource
    pages: list[PageText]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class TextUnavailable(Exception):
    """The source exists but its text cannot be downloaded (lending-only or view-only)."""
