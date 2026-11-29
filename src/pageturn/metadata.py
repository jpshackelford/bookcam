"""Book identification stages and bibliographic metadata extraction (offline heuristics + optional LLM)."""

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any


@dataclass(frozen=True)
class IdentifyStage:
    role: str
    title: str
    subtitle: str
    allow_non_paper: bool = False  # covers and spine may be dark or colored
    multi: bool = False  # True for multi-page stages like Table of Contents


IDENTIFY_STAGES: tuple[IdentifyStage, ...] = (
    IdentifyStage("front_cover", "FRONT COVER", "place front cover (Space to skip)", allow_non_paper=True),
    IdentifyStage("back_cover", "BACK COVER", "place back cover (Space to skip)", allow_non_paper=True),
    IdentifyStage("spine", "BOOK SPINE", "show book spine (Space to skip)", allow_non_paper=True),
    IdentifyStage("title_page", "TITLE PAGE", "open to title page (Space to skip)"),
    IdentifyStage("copyright_page", "COPYRIGHT PAGE", "open to copyright page (Space to skip)"),
    IdentifyStage("toc", "TABLE OF CONTENTS", "turn TOC pages (Space/Enter for body)", multi=True),
)

COVER_ROLES = {"front_cover", "back_cover", "spine"}
FRONTMATTER_ROLES = {s.role for s in IDENTIFY_STAGES}


@dataclass
class TocEntry:
    title: str
    page: str | None = None


@dataclass
class BookMetadata:
    title: str | None = None
    subtitle: str | None = None
    authors: list[str] = field(default_factory=list)
    publisher: str | None = None
    year: int | None = None
    isbn: list[str] = field(default_factory=list)
    edition: str | None = None
    lccn: str | None = None
    toc: list[TocEntry] = field(default_factory=list)
    frontmatter_images: dict[str, list[str]] = field(default_factory=dict)
    extraction_method: str = "heuristics"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BookMetadata":
        toc = [TocEntry(e["title"], e.get("page")) for e in data.get("toc", []) if isinstance(e, dict) and e.get("title")]
        return cls(
            title=data.get("title"),
            subtitle=data.get("subtitle"),
            authors=list(data.get("authors") or []),
            publisher=data.get("publisher"),
            year=data.get("year"),
            isbn=list(data.get("isbn") or []),
            edition=data.get("edition"),
            lccn=data.get("lccn"),
            toc=toc,
            frontmatter_images={k: list(v) for k, v in (data.get("frontmatter_images") or {}).items()},
            extraction_method=data.get("extraction_method", "heuristics"),
        )

    def format_header(self) -> str:
        """Render a human-readable YAML-style metadata header for the top of book.txt."""
        lines = ["---"]
        if self.title:
            lines.append(f"title: {self.title}")
        if self.subtitle:
            lines.append(f"subtitle: {self.subtitle}")
        if self.authors:
            lines.append(f"authors: {', '.join(self.authors)}")
        if self.publisher:
            lines.append(f"publisher: {self.publisher}")
        if self.year:
            lines.append(f"year: {self.year}")
        if self.edition:
            lines.append(f"edition: {self.edition}")
        if self.isbn:
            lines.append(f"isbn: {', '.join(self.isbn)}")
        if self.lccn:
            lines.append(f"lccn: {self.lccn}")
        if self.toc:
            lines.append("toc:")
            for entry in self.toc:
                pg = f" (p. {entry.page})" if entry.page else ""
                lines.append(f"  - {entry.title}{pg}")
        lines.append("---")
        return "\n".join(lines)


def _valid_isbn13(digits: str) -> bool:
    if len(digits) != 13 or not digits.isdigit() or not digits.startswith(("978", "979")):
        return False
    total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(digits[:12]))
    return (10 - (total % 10)) % 10 == int(digits[12])


def _valid_isbn10(digits: str) -> bool:
    if len(digits) != 10 or not digits[:9].isdigit() or not (digits[9].isdigit() or digits[9] == "X"):
        return False
    total = sum(int(d) * (10 - i) for i, d in enumerate(digits[:9]))
    check = 10 if digits[9] == "X" else int(digits[9])
    return (total + check) % 11 == 0


def extract_isbns(text: str) -> list[str]:
    """Extract checksum-validated ISBN-13 and ISBN-10 strings from OCR text."""
    found: list[str] = []
    for m in re.finditer(r"(?<!\d)(?:97[89][\d\-\s]{10,16}\d|[\d][\d\-\s]{8,13}[\dXx])(?!\d)", text):
        cleaned = re.sub(r"[\-\s]", "", m.group(0)).upper()
        if len(cleaned) == 13 and _valid_isbn13(cleaned):
            if cleaned not in found:
                found.append(cleaned)
        elif len(cleaned) == 10 and _valid_isbn10(cleaned):
            if cleaned not in found:
                found.append(cleaned)
    return found


def extract_year(text: str) -> int | None:
    """Find publication/copyright year (1800..2099), preferring explicit copyright or published lines."""
    priority_patterns = [
        r"(?:copyright|©|\(c\))\s*(?:by\s+[^0-9\n]{0,40})?((?:19|20)\d{2})",
        r"(?:first\s+published|published(?:\s+in)?|printing|edition)[^\n]{0,30}((?:19|20)\d{2})",
    ]
    for pat in priority_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    years = [int(y) for y in re.findall(r"\b((?:18|19|20)\d{2})\b", text)]
    return max(years) if years else None


def extract_publisher(text: str) -> str | None:
    """Extract publisher name from copyright or title page text."""
    m = re.search(r"published\s+by\s+([A-Z][A-Za-z0-9&',.\- ]{2,60})", text, flags=re.IGNORECASE)
    if m:
        return re.split(r"[\n;•|]", m.group(1))[0].strip(" .,-")
    for line in text.splitlines():
        s = line.strip()
        if 4 <= len(s) <= 70 and re.search(
            r"\b(University Press|Press|Publishing|Publishers|Publications|Books|House|Harper|Penguin|Routledge|Macmillan|Wiley|Springer|O'Reilly|MIT Press)\b",
            s,
            flags=re.IGNORECASE,
        ):
            if not re.search(r"(copyright|rights reserved|isbn|printed in|catalog)", s, flags=re.IGNORECASE):
                return s.strip(" .,-")
    return None


def extract_lccn(text: str) -> str | None:
    m = re.search(
        r"Library of Congress[^\n]{0,40}?(?:Number|No\.?)[:\s]+([0-9\-]{6,14})",
        text,
        flags=re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def extract_edition(text: str) -> str | None:
    m = re.search(
        r"\b((?:first|second|third|fourth|fifth|revised|updated|\d+(?:st|nd|rd|th))\s+edition)\b",
        text,
        flags=re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def extract_toc(text: str) -> list[TocEntry]:
    """Parse table-of-contents lines of the form 'Chapter Title ... 42' or 'iv'."""
    entries: list[TocEntry] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"(?:table\s+of\s+)?contents", line, flags=re.IGNORECASE):
            continue
        m = re.match(r"^(.+?)(\s*\.{2,}\s*|\s+)(\d{1,4}|[ivxlcdm]{1,6})$", line, flags=re.IGNORECASE)
        if m:
            sep = m.group(2)
            title = re.sub(r"\s*\.{2,}\s*$", "", m.group(1)).strip(" -–—·.")
            page = m.group(3).strip()
            # Avoid treating trailing historical years (e.g. "18 June 1349") as page numbers unless leader dots exist.
            if page.isdigit() and 1000 <= int(page) <= 2099 and "." not in sep:
                continue
            if len(title) >= 2 and not re.fullmatch(r"\d+", title):
                entries.append(TocEntry(title=title, page=page))
    return entries


def _title_and_authors_from_lines(lines: list[Any], fallback_text: str) -> tuple[str | None, str | None, list[str]]:
    """Heuristic title/subtitle/author extraction from title-page or cover lines."""
    clean = [
        ln for ln in lines
        if ln.text.strip()
        and not re.fullmatch(r"\d{1,4}", ln.text.strip())
        and not re.search(r"\b(isbn|copyright|press|publishers?|publishing)\b", ln.text, flags=re.IGNORECASE)
    ]
    if clean:
        ordered = sorted(clean, key=lambda ln: (ln.y0 + ln.y1) / 2)
        heights = [max(0.005, ln.y1 - ln.y0) for ln in ordered]
        max_h = max(heights)
        title_lines = [ln.text.strip() for ln, h in zip(ordered, heights) if h >= 0.72 * max_h and ln.y0 < 0.65]
        title = " ".join(title_lines) if title_lines else ordered[0].text.strip()
        remaining = [ln.text.strip() for ln in ordered if ln.text.strip() not in title_lines]
    else:
        non_empty = [s.strip() for s in fallback_text.splitlines() if s.strip()]
        if not non_empty:
            return None, None, []
        title = non_empty[0]
        remaining = non_empty[1:]

    subtitle = None
    authors: list[str] = []
    for s in remaining:
        m = re.match(r"^(?:by|edited by|translated by)\s+(.+)$", s, flags=re.IGNORECASE)
        if m:
            parts = re.split(r"\s*(?:,|&|\band\b)\s*", m.group(1).strip())
            authors.extend(p.strip() for p in parts if len(p.strip()) >= 3)
        elif not authors and re.fullmatch(r"[A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){1,3}", s):
            authors.append(s)
        elif subtitle is None and len(s.split()) >= 3 and len(s) <= 100:
            subtitle = s
    return title, subtitle, authors


def extract_metadata_heuristics(records: list[Any]) -> BookMetadata:
    """Extract bibliographic metadata from frontmatter CaptureRecords using local offline heuristics."""
    by_role: dict[str, list[Any]] = {}
    frontmatter_images: dict[str, list[str]] = {}
    for rec in records:
        role = getattr(rec, "role", "body")
        if role not in FRONTMATTER_ROLES:
            continue
        by_role.setdefault(role, []).append(rec)
        frontmatter_images.setdefault(role, []).append(rec.image_path.name)

    def role_text(role: str) -> str:
        chunks = []
        for rec in by_role.get(role, []):
            if rec.result is not None and rec.result.full_text.strip():
                chunks.append(rec.result.full_text)
        return "\n".join(chunks)

    def role_lines(role: str) -> list[Any]:
        out = []
        for rec in by_role.get(role, []):
            if rec.result is not None:
                out.extend(rec.result.lines)
        return out

    title_txt = role_text("title_page")
    cover_txt = role_text("front_cover")
    back_txt = role_text("back_cover")
    spine_txt = role_text("spine")
    copy_txt = role_text("copyright_page")
    toc_txt = role_text("toc")

    if title_txt.strip() or role_lines("title_page"):
        title, subtitle, authors = _title_and_authors_from_lines(role_lines("title_page"), title_txt)
    elif cover_txt.strip() or role_lines("front_cover"):
        title, subtitle, authors = _title_and_authors_from_lines(role_lines("front_cover"), cover_txt)
    else:
        title, subtitle, authors = _title_and_authors_from_lines(role_lines("spine"), spine_txt)

    if not authors and cover_txt.strip():
        _, _, cover_authors = _title_and_authors_from_lines(role_lines("front_cover"), cover_txt)
        authors = cover_authors

    all_bib_text = "\n".join(t for t in (copy_txt, back_txt, title_txt, cover_txt, spine_txt) if t)
    isbns = extract_isbns(all_bib_text)
    year = extract_year(copy_txt) or extract_year(title_txt) or extract_year(back_txt)
    publisher = extract_publisher(copy_txt) or extract_publisher(title_txt) or extract_publisher(spine_txt)
    lccn = extract_lccn(copy_txt)
    edition = extract_edition(copy_txt) or extract_edition(title_txt)
    toc = extract_toc(toc_txt)

    return BookMetadata(
        title=title,
        subtitle=subtitle,
        authors=authors,
        publisher=publisher,
        year=year,
        isbn=isbns,
        edition=edition,
        lccn=lccn,
        toc=toc,
        frontmatter_images=frontmatter_images,
        extraction_method="heuristics",
    )


_LLM_BIB_PROMPT = """Extract bibliographic metadata from the OCR text of a book's front/back cover, spine,
title page, copyright page, and table of contents.
Return ONLY a JSON object with these keys (use null or [] when unknown):
{
  "title": string | null,
  "subtitle": string | null,
  "authors": [string],
  "publisher": string | null,
  "year": integer | null,
  "isbn": [string],
  "edition": string | null,
  "lccn": string | null,
  "toc": [{"title": string, "page": string | null}]
}"""


def extract_metadata_with_llm(
    records: list[Any],
    model: str,
    base_url: str | None = None,
    api_key: str = "not-needed-for-local-servers",
) -> BookMetadata:
    """Combine local heuristics with structured JSON extraction from an OpenAI-compatible LLM."""
    base = extract_metadata_heuristics(records)
    sections = []
    for role in ("front_cover", "back_cover", "spine", "title_page", "copyright_page", "toc"):
        texts = [
            rec.result.full_text
            for rec in records
            if getattr(rec, "role", "body") == role and rec.result is not None and rec.result.full_text.strip()
        ]
        if texts:
            sections.append(f"=== {role.upper()} ===\n" + "\n\n".join(texts))
    if not sections:
        return base

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _LLM_BIB_PROMPT},
            {"role": "user", "content": "\n\n".join(sections)},
        ],
    )
    raw = response.choices[0].message.content or "{}"
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    data = json.loads(match.group(0) if match else raw)

    llm_isbns = extract_isbns(" ".join(str(x) for x in (data.get("isbn") or [])))
    merged_isbns = list(dict.fromkeys([*base.isbn, *llm_isbns]))
    toc = [
        TocEntry(str(e["title"]).strip(), None if e.get("page") is None else str(e["page"]).strip())
        for e in (data.get("toc") or [])
        if isinstance(e, dict) and str(e.get("title", "")).strip()
    ] or base.toc
    year = data.get("year")
    if isinstance(year, str) and year.isdigit():
        year = int(year)
    if not isinstance(year, int):
        year = base.year

    return BookMetadata(
        title=data.get("title") or base.title,
        subtitle=data.get("subtitle") or base.subtitle,
        authors=[str(a).strip() for a in (data.get("authors") or []) if str(a).strip()] or base.authors,
        publisher=data.get("publisher") or base.publisher,
        year=year,
        isbn=merged_isbns,
        edition=data.get("edition") or base.edition,
        lccn=data.get("lccn") or base.lccn,
        toc=toc,
        frontmatter_images=base.frontmatter_images,
        extraction_method=f"llm:{model}",
    )


_TOC_HEADER_RE = re.compile(r"^\s*(?:table\s+of\s+)?contents\s*$", re.IGNORECASE | re.MULTILINE)
_BODY_START_RE = re.compile(
    r"^\s*(?:chapter\s+(?:1|i|one)\b|part\s+(?:1|i|one)\b|introduction\b|preface\b|prologue\b)",
    re.IGNORECASE | re.MULTILINE,
)


def is_end_of_toc(result: Any, toc_pages_seen: int) -> bool:
    """Detect when a capture taken during the multi-page TOC stage has crossed into body prose.

    Requires at least one TOC page already captured so the first TOC page is never skipped.
    """
    if toc_pages_seen < 1 or result is None:
        return False
    text = (result.full_text or "").strip()
    if not text:
        return False
    if _TOC_HEADER_RE.search(text[:300]):
        return False

    # Prefer raw Vision line geometry when available; fall back to text lines.
    raw_lines = [ln.text.strip() for ln in getattr(result, "lines", []) if ln.text.strip()]
    if not raw_lines:
        raw_lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(raw_lines) < 3:
        return False

    toc_entries = extract_toc(text)
    toc_ratio = len(toc_entries) / max(len(raw_lines), 1)
    prose_lines = sum(
        1 for s in raw_lines
        if len(s) >= 45 and not re.search(r"\s+(?:\d{1,4}|[ivxlcdm]{1,6})\s*$", s, re.IGNORECASE)
    )
    pages = getattr(result, "pages", [])
    has_page_one = any(str(getattr(p, "label", "") or "").strip() == "1" for p in pages)
    has_body_heading = bool(_BODY_START_RE.search(text[:400]))

    if prose_lines >= 6 and toc_ratio < 0.20:
        return True
    if (has_page_one or has_body_heading) and prose_lines >= 3 and toc_ratio < 0.25:
        return True
    return False
