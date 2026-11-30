"""Data types shared by the catalog sources, the matcher and the text fetcher."""

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Access = Literal["full", "view_only", "unverified", "restricted"]
"""full: public domain, downloadable. view_only: read online. unverified: downloadable but may be
in copyright, so fetched only with proof of possession. restricted: lending-only, no text."""
TextMatch = Literal["edition", "work"]
Basis = Literal["public_domain", "possession"]

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Possession:
    """Proof that the owner holds the physical book: their own captures of its title and
    copyright pages. The caller is responsible for tying it to the book the text is for."""

    title_sha256: str
    copyright_sha256: str
    captured_at: str | None = None
    camera: str | None = None

    def __post_init__(self) -> None:
        for digest in (self.title_sha256, self.copyright_sha256):
            if not _SHA256.fullmatch(digest):
                raise ValueError(f"not a lowercase hex SHA-256: {digest!r}")
        if self.title_sha256 == self.copyright_sha256:
            raise ValueError("the title page and copyright page must be different captures")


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
    basis: Basis
    possession: Possession | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class TextUnavailable(Exception):
    """The source exists but its text cannot be downloaded (lending-only or view-only)."""
