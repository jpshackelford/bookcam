"""SQLite-backed book library for recognizing known books and tracking onboarding checklists."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .metadata import BookMetadata, IDENTIFY_STAGES, extract_isbns

CHECKLIST_ROLES: tuple[str, ...] = tuple(s.role for s in IDENTIFY_STAGES)

_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "about", "book",
    "press", "university", "edition", "published", "copyright", "isbn", "printed",
    "all", "rights", "reserved", "new", "york", "london", "contents", "table",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sig_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in _STOP_WORDS and not w.isdigit()}


def make_fingerprint(texts: list[str], max_tokens: int = 80) -> str:
    """Create a compact deterministic token fingerprint from cover/title/copyright OCR text."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for t in texts:
        for w in re.findall(r"[a-z0-9]{3,}", t.lower()):
            if w in _STOP_WORDS or w.isdigit() or w in seen_set:
                continue
            seen_set.add(w)
            seen.append(w)
            if len(seen) >= max_tokens:
                return " ".join(seen)
    return " ".join(seen)


@dataclass
class BookEntry:
    id: int
    title: str | None = None
    subtitle: str | None = None
    authors: list[str] = field(default_factory=list)
    publisher: str | None = None
    year: int | None = None
    isbn: list[str] = field(default_factory=list)
    checklist: dict[str, str] = field(default_factory=dict)
    fingerprint: str = ""
    scan_dir: str = ""
    capture_count: int = 0
    body_captures: int = 0

    @property
    def display_title(self) -> str:
        if self.title:
            return self.title
        if self.isbn:
            return f"ISBN {self.isbn[0]}"
        return f"Book #{self.id}"

    @property
    def missing_roles(self) -> list[str]:
        return [r for r in CHECKLIST_ROLES if self.checklist.get(r) not in ("done", "skipped")]


class BookLibrary:
    """Persistent SQLite database of known books, onboarding checklist state, and scanned pages."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    subtitle TEXT,
                    authors_json TEXT NOT NULL DEFAULT '[]',
                    publisher TEXT,
                    year INTEGER,
                    isbn_json TEXT NOT NULL DEFAULT '[]',
                    lccn TEXT,
                    edition TEXT,
                    toc_json TEXT NOT NULL DEFAULT '[]',
                    checklist_json TEXT NOT NULL DEFAULT '{}',
                    fingerprint TEXT NOT NULL DEFAULT '',
                    scan_dir TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS captures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    book_id INTEGER NOT NULL,
                    capture_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    labels_json TEXT NOT NULL DEFAULT '[]',
                    image_name TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(book_id, capture_index),
                    FOREIGN KEY(book_id) REFERENCES books(id)
                );
                """
            )
            self._conn.commit()

    def _row_to_entry(self, row: sqlite3.Row) -> BookEntry:
        counts = self._conn.execute(
            "SELECT COUNT(*) AS total, SUM(CASE WHEN role = 'body' THEN 1 ELSE 0 END) AS body FROM captures WHERE book_id = ?",
            (row["id"],),
        ).fetchone()
        return BookEntry(
            id=int(row["id"]),
            title=row["title"],
            subtitle=row["subtitle"],
            authors=json.loads(row["authors_json"] or "[]"),
            publisher=row["publisher"],
            year=row["year"],
            isbn=json.loads(row["isbn_json"] or "[]"),
            checklist=json.loads(row["checklist_json"] or "{}"),
            fingerprint=row["fingerprint"] or "",
            scan_dir=row["scan_dir"] or "",
            capture_count=int(counts["total"] or 0),
            body_captures=int(counts["body"] or 0),
        )

    def list_books(self) -> list[BookEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM books ORDER BY updated_at DESC, id DESC").fetchall()
            return [self._row_to_entry(r) for r in rows]

    def get_book(self, book_id: int) -> BookEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
            return self._row_to_entry(row) if row else None

    def identify_book(
        self,
        text: str,
        isbns: list[str] | None = None,
        title: str | None = None,
    ) -> tuple[BookEntry, str] | None:
        """Match OCR text / ISBNs against known books in SQLite. Returns (BookEntry, match_reason) or None."""
        found_isbns = set(isbns if isbns is not None else extract_isbns(text))
        query_tokens = _sig_tokens((title or "") + " " + text)

        books = self.list_books()
        # 1. Exact ISBN match (highest confidence)
        if found_isbns:
            for b in books:
                if found_isbns.intersection(b.isbn):
                    return b, "isbn"

        # 2. Title token containment / fingerprint Jaccard match
        best: tuple[float, BookEntry, str] | None = None
        for b in books:
            if b.title:
                title_tokens = _sig_tokens(b.title)
                if len(title_tokens) >= 2 and query_tokens:
                    overlap = len(title_tokens & query_tokens)
                    cov = overlap / len(title_tokens)
                    if overlap >= 2 and cov >= 0.80:
                        score = 1.0 + cov
                        if best is None or score > best[0]:
                            best = (score, b, "title")
                            continue
            fp_tokens = _sig_tokens(b.fingerprint)
            if len(fp_tokens) >= 4 and len(query_tokens) >= 4:
                shared = len(fp_tokens & query_tokens)
                jaccard = shared / len(fp_tokens | query_tokens)
                if shared >= 4 and jaccard >= 0.45:
                    if best is None or jaccard > best[0]:
                        best = (jaccard, b, "fingerprint")

        if best is not None:
            return best[1], best[2]
        return None

    def create_book(
        self,
        scan_dir: str | Path = "",
        metadata: BookMetadata | None = None,
        checklist: dict[str, str] | None = None,
        fingerprint: str = "",
    ) -> int:
        now = _now_iso()
        ck = {r: "todo" for r in CHECKLIST_ROLES}
        if checklist:
            ck.update(checklist)
        meta = metadata or BookMetadata()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO books (
                    title, subtitle, authors_json, publisher, year, isbn_json,
                    lccn, edition, toc_json, checklist_json, fingerprint, scan_dir,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.title,
                    meta.subtitle,
                    json.dumps(meta.authors),
                    meta.publisher,
                    meta.year,
                    json.dumps(meta.isbn),
                    meta.lccn,
                    meta.edition,
                    json.dumps([{"title": e.title, "page": e.page} for e in meta.toc]),
                    json.dumps(ck),
                    fingerprint,
                    str(scan_dir),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_book(
        self,
        book_id: int,
        metadata: BookMetadata | None = None,
        checklist: dict[str, str] | None = None,
        fingerprint: str | None = None,
        scan_dir: str | Path | None = None,
    ) -> None:
        existing = self.get_book(book_id)
        if existing is None:
            return
        now = _now_iso()
        ck = dict(existing.checklist)
        if checklist:
            for k, v in checklist.items():
                if ck.get(k) != "done" or v == "done":
                    ck[k] = v

        title = metadata.title if (metadata and metadata.title) else existing.title
        subtitle = metadata.subtitle if (metadata and metadata.subtitle) else existing.subtitle
        authors = metadata.authors if (metadata and metadata.authors) else existing.authors
        publisher = metadata.publisher if (metadata and metadata.publisher) else existing.publisher
        year = metadata.year if (metadata and metadata.year) else existing.year
        isbns = list(dict.fromkeys([*existing.isbn, *(metadata.isbn if metadata else [])]))
        fp = fingerprint if fingerprint else existing.fingerprint
        if fingerprint and existing.fingerprint and fingerprint != existing.fingerprint:
            fp = make_fingerprint([existing.fingerprint, fingerprint])
        sdir = str(scan_dir) if scan_dir else existing.scan_dir

        with self._lock:
            self._conn.execute(
                """
                UPDATE books
                SET title = ?, subtitle = ?, authors_json = ?, publisher = ?, year = ?,
                    isbn_json = ?, checklist_json = ?, fingerprint = ?, scan_dir = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title,
                    subtitle,
                    json.dumps(authors),
                    publisher,
                    year,
                    json.dumps(isbns),
                    json.dumps(ck),
                    fp,
                    sdir,
                    now,
                    book_id,
                ),
            )
            if metadata and (metadata.lccn or metadata.edition or metadata.toc):
                self._conn.execute(
                    "UPDATE books SET lccn = COALESCE(?, lccn), edition = COALESCE(?, edition), toc_json = ? WHERE id = ?",
                    (
                        metadata.lccn,
                        metadata.edition,
                        json.dumps([{"title": e.title, "page": e.page} for e in metadata.toc]),
                        book_id,
                    ),
                )
            self._conn.commit()

    def record_capture(
        self,
        book_id: int,
        capture_index: int,
        role: str,
        labels: list[str],
        image_name: str,
    ) -> None:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO captures (book_id, capture_index, role, labels_json, image_name, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(book_id, capture_index) DO UPDATE SET
                    role = excluded.role,
                    labels_json = excluded.labels_json,
                    image_name = excluded.image_name
                """,
                (book_id, capture_index, role, json.dumps(labels), image_name, now),
            )
            self._conn.execute("UPDATE books SET updated_at = ? WHERE id = ?", (now, book_id))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
