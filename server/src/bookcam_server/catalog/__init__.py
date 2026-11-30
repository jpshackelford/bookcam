"""Public catalog lookup (Library of Congress, Open Library) and online text discovery."""

from .records import BookQuery, BookText, Edition, PageText, TextSource, TextUnavailable
from .service import Results, fetch_text, find_texts, lookup, new_client

__all__ = [
    "BookQuery",
    "BookText",
    "Edition",
    "PageText",
    "Results",
    "TextSource",
    "TextUnavailable",
    "fetch_text",
    "find_texts",
    "lookup",
    "new_client",
]
