"""Neutralise customer-supplied text before it reaches an admin channel or a log."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

#: C0/C1 controls plus bidi overrides/isolates and zero-width characters.
_UNSAFE_RE = re.compile(
    "[\\x00-\\x1f\\x7f-\\x9f\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u2069\\ufeff]"
)
_SPACE_RE = re.compile(r"\s+")
ELLIPSIS = "\N{HORIZONTAL ELLIPSIS}"


def clean_field(value: object, *, max_len: int = 64) -> str:
    """One inert line: NFKC, no control/bidi characters, collapsed spaces, truncated."""
    text = unicodedata.normalize("NFKC", str(value))
    text = _SPACE_RE.sub(" ", _UNSAFE_RE.sub(" ", text)).strip()
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + ELLIPSIS
    return text


def html_escape_field(value: object, *, max_len: int = 64) -> str:
    """``clean_field`` + HTML escaping (Telegram messages use ``parse_mode=HTML``)."""
    return html.escape(clean_field(value, max_len=max_len), quote=True)


def redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Replace every occurrence of a secret (token, API key) with ``***``."""
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    return text


def display_name(first: str, last: str, *, full: bool = False) -> str:
    """``John S.`` (data minimisation) or the full name when explicitly configured."""
    first_clean = clean_field(first, max_len=32)
    last_clean = clean_field(last, max_len=32)
    if full or not last_clean:
        return f"{first_clean} {last_clean}".strip()
    return f"{first_clean} {last_clean[0]}."
