"""Validate uploaded PDFs, parse them safely and derive metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import PurePath

from src.config import ROOT, Settings
from src.documents.chunker import chunk_document
from src.documents.models import CaptionedTable, Document, DocumentError
from src.security import clean_text

_ERRORS = {
    "encrypted": "is encrypted or password protected. Upload an unprotected copy.",
    "malformed": "could not be read. The PDF appears to be damaged or malformed.",
    "memory": "needed too much memory to parse.",
}
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
# Only date words may sit between the keyword and the year, so prose such as
# "published a method in 1973" is not read as this paper's date.
_YEAR = re.compile(
    r"(?i)\b(?:published|accepted|received|copyright|preprint|fictional year|\(c\)|©)"
    rf"[\s:,.]*(?:(?:on|in|online)\s+)?(?:\d{{1,2}}(?:st|nd|rd|th)?[\s-]+)?"
    rf"(?:{_MONTH}[\s-]*(?:\d{{1,2}},?\s+)?)?((?:19|20)\d{{2}})\b"
)


def safe_filename(name: str) -> str:
    """Keep only the base name, without control characters."""
    base = clean_text(PurePath(name.replace("\\", "/")).name)
    return base[:120] or "document.pdf"


def file_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run_worker(data: bytes, max_pages: int, settings: Settings) -> dict:
    handle, path = tempfile.mkstemp(suffix=".pdf", prefix="citeluma-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        # The parser process does not need, and is not given, any API keys.
        env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET|MAILTO", k)}
        done = subprocess.run(
            [sys.executable, "-m", "src.documents.worker", path, str(max_pages),
             str(settings.parser_memory_mb)],
            cwd=ROOT, env=env, capture_output=True, timeout=settings.parser_timeout_s, check=False,
        )
        return json.loads(done.stdout) if done.returncode == 0 else {"error": "malformed"}
    except subprocess.TimeoutExpired as exc:
        raise DocumentError(f"Parsing exceeded {settings.parser_timeout_s} seconds.") from exc
    except json.JSONDecodeError:
        return {"error": "malformed"}
    finally:
        if os.path.exists(path):
            os.unlink(path)


def parse_pdf(
    data: bytes,
    filename: str,
    settings: Settings,
    count_tokens: Callable[[str], int],
    remaining_pages: int | None = None,
) -> Document:
    """Validate and parse one PDF. Raises DocumentError with a user-facing reason."""
    name = safe_filename(filename)
    if not data:
        raise DocumentError(f"{name} is empty.")
    if len(data) > settings.max_file_mb * 1024 * 1024:
        raise DocumentError(f"{name} is larger than {settings.max_file_mb} MB.")
    if b"%PDF-" not in data[:1024]:
        raise DocumentError(f"{name} is not a PDF file.")
    budget = settings.max_total_pages if remaining_pages is None else remaining_pages
    result = _run_worker(data, budget, settings)
    error = result.get("error")
    if error == "too_many_pages":
        raise DocumentError(
            f"{name} has {result['pages']} pages; only {budget} of the "
            f"{settings.max_total_pages} combined-page allowance remain."
        )
    if error:
        raise DocumentError(f"{name} {_ERRORS.get(error, _ERRORS['malformed'])}")

    pages = [clean_text(page) for page in result["pages"]]
    letters = [sum(c.isalnum() for c in page) for page in pages]
    if not pages or sum(letters) < 200 or sum(n >= 80 for n in letters) == 0:
        raise DocumentError(
            f"{name} has almost no extractable text. Scanned or image-only PDFs are not supported."
        )
    digest = file_digest(data)
    document = Document(doc_id="d" + digest[:12], filename=name, sha256=digest, pages=pages)
    document.tables = {int(k): v for k, v in result["tables"].items()}
    for item in result.get("captioned", []):
        rows = [[clean_text(cell) for cell in row] for row in item["rows"]]
        caption = clean_text(item["caption"])
        document.captioned_tables.append(CaptionedTable(item["page"], caption, rows))
        document.tables.setdefault(item["page"], []).append(rows)
    weak = [i + 1 for i, n in enumerate(letters) if n < 80]
    if weak:
        document.warnings.append(f"Little text was extracted from page(s) {weak}.")
    joined = "".join(pages)
    if joined.count("(cid:") > 20 or joined.count("\ufffd") > 20:
        document.warnings.append("Some characters could not be decoded. Check quotes carefully.")
    _fill_metadata(document, result)
    document.chunks = chunk_document(
        document, count_tokens, settings.chunk_tokens, settings.chunk_overlap
    )
    return document


def _fill_metadata(document: Document, result: dict) -> None:
    """Set only metadata that has an identifiable source; leave the rest unset."""
    meta = result.get("metadata", {})
    title = clean_text(meta.get("Title", "")).strip()
    if len(title) >= 8 and not re.search(r"(?i)untitled|\.(docx?|tex|dvi|pdf)$|^microsoft", title):
        document.title, document.provenance["title"] = title, "embedded PDF metadata"
    elif result.get("layout_title"):
        document.title = clean_text(result["layout_title"])
        document.provenance["title"] = "largest text on page 1"
    author = clean_text(meta.get("Author", "")).strip()
    if author and author.lower() not in {"anonymous", "unknown", "admin", "user"}:
        document.authors = [a.strip() for a in re.split(r";|\band\b", author) if a.strip()]
        document.provenance["authors"] = "embedded PDF metadata"
    match = _YEAR.search(document.pages[0])
    if match:
        document.year, document.provenance["year"] = int(match.group(1)), "dated line on page 1"
