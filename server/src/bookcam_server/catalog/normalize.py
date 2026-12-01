"""Normalization of titles, names, publishers and identifiers for matching catalog records."""

import re
import unicodedata

_LEADING_ARTICLE = re.compile(r"^(?:the|a|an)\s+")
_PUBLISHER_NOISE = {
    "the",
    "and",
    "co",
    "company",
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "publisher",
    "publishers",
    "publishing",
    "pub",
    "sons",
    "son",
    "brothers",
    "bros",
}


def fold(text: str) -> str:
    """Lowercase, strip accents and punctuation, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    words = re.sub(r"[^a-z0-9]+", " ", ascii_only.lower())
    return " ".join(words.split())


def normalize_title(title: str) -> str:
    return _LEADING_ARTICLE.sub("", fold(title))


def surname(name: str) -> str:
    """Return the folded surname from 'London, Jack, 1876-1916' or 'Jack London'."""
    if "," in name:
        return fold(name.split(",", 1)[0])
    parts = fold(name).split()
    return parts[-1] if parts else ""


def publisher_tokens(publisher: str) -> set[str]:
    return {w for w in fold(publisher).split() if w not in _PUBLISHER_NOISE and len(w) > 1}


def first_year(text: str | None) -> int | None:
    if not text:
        return None
    m = re.search(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)", text)
    return int(m.group(1)) if m else None


def normalize_lccn(raw: str) -> str | None:
    """Normalize an LCCN as printed ('03-8560', 'sn 85-1234', '2009008593') to its canonical form.

    Follows the Library of Congress normalization rules: drop spaces and anything after a '/',
    then zero-pad the serial after a hyphen to six digits.
    """
    s = re.sub(r"\s+", "", raw).split("/", 1)[0].lower()
    m = re.fullmatch(r"([a-z]{0,3})(\d{2}|\d{4})-(\d{1,6})", s)
    if m:
        s = f"{m.group(1)}{m.group(2)}{int(m.group(3)):06d}"
    return s if re.fullmatch(r"[a-z]{0,3}(?:\d{8}|\d{10})", s) else None


def isbn10_to_13(isbn10: str) -> str:
    core = "978" + isbn10[:9]
    total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core))
    return core + str((10 - total % 10) % 10)


def isbn_variants(isbn13: str) -> list[str]:
    """The ISBN-13 plus its ISBN-10 form; older catalog records index only the ISBN-10."""
    if not isbn13.startswith("978"):
        return [isbn13]
    core = isbn13[3:12]
    check = (11 - sum(int(d) * (10 - i) for i, d in enumerate(core)) % 11) % 11
    return [isbn13, core + ("X" if check == 10 else str(check))]


def normalize_isbn(raw: str) -> str | None:
    """Return the ISBN-13 form of an ISBN-10 or ISBN-13, or None if it is not one."""
    s = re.sub(r"[^0-9Xx]", "", raw).upper()
    if len(s) == 13 and s.isdigit():
        return s
    if len(s) == 10 and s[:9].isdigit():
        return isbn10_to_13(s)
    return None
