"""Helpers for handling untrusted text, URLs, spreadsheet cells and logs."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~$])")
_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{8,}"),
    re.compile(
        r"(?i)(api[_-]?key|authorization|bearer)([\"'=:\s]+(?:bearer\s+)?)[A-Za-z0-9._\-]{6,}"
    ),
    re.compile(r"(?i)(mailto=)[^&\s]+"),
]
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069]")


def clean_text(text: str) -> str:
    """Remove control and bidirectional-override characters."""
    return _CONTROL.sub("", text or "")


def md_escape(text: str) -> str:
    """Escape untrusted text so Markdown renders it literally."""
    return _MD_SPECIAL.sub(r"\\\1", clean_text(text)).replace("\n", " ")


def safe_markdown(text: str) -> str:
    """Allow math and tables in model text while removing HTML, images and links."""
    text = clean_text(text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\[[^\]]*\]", r"\1", text)
    text = re.sub(r"^\s*\[[^\]]+\]:\s*\S+.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"(?i)\b(https?|javascript|data):", r"\1[:]", text)
    text = re.sub(r"(?i)\bwww\.", "www[.]", text)
    # Model text must not be able to draw its own status badges or coloured labels.
    text = re.sub(r":([a-z]+(?:-badge|-background)?)\[", r":\1\\[", text)
    return text.replace("<", "&lt;")


def safe_url(url: str | None) -> str | None:
    """Return the URL only if it is a plain http(s) link without credentials."""
    if not url or len(url) > 2000 or any(c.isspace() or c in '<>"()`\\' for c in url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname or "@" in parts.netloc:
        return None
    return url


def csv_safe(value: object) -> str:
    """Neutralise spreadsheet formula injection by prefixing risky cells with a quote."""
    text = clean_text("" if value is None else str(value))
    if text.lstrip().startswith(("=", "+", "-", "@", "|", "%")) or text.startswith(("\t", "\r")):
        return "'" + text
    return text


def redact(message: str) -> str:
    """Strip keys and contact addresses from a message before it is shown or logged."""
    for pattern in _SECRET_PATTERNS:
        message = pattern.sub(
            lambda m: (m.group(1) + m.group(2) if m.lastindex == 2 else "") + "[redacted]", message
        )
    return message[:500]
