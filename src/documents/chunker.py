"""Page-aware, sentence-friendly chunking with exact character offsets."""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from src.documents.models import Chunk, Document
from src.documents.worker import TABLE_MARKER

HEADING = re.compile(
    r"^\s*(?:(?:\d+|[IVX]+)(?:\.\d+)*\.?\s+)?"
    r"(abstract|summary|statement of need|introduction|background|related work|"
    r"materials and methods|"
    r"methods?|methodology|"
    r"data|datasets?|data and preprocessing|study design|experiments?|experimental setup|"
    r"training|evaluation|results?|results and discussion|discussion|limitations|"
    r"conclusions?|references|bibliography)\s*:?\s*$",
    re.IGNORECASE,
)
_BOUNDARY = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z0-9(\[])|\n")


def approx_tokens(text: str) -> int:
    """Conservative token estimate used when the model tokenizer is unavailable."""
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return math.ceil(sum(1 + len(p) // 9 for p in pieces) * 1.15)


def _units(page: str, count: Callable[[str], int], limit: int) -> list[tuple[int, int, int]]:
    """Split a page into (start, end, tokens) sentence or line spans no longer than limit."""
    spans, start = [], 0
    for match in _BOUNDARY.finditer(page):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(page)))
    units = []
    for begin, end in spans:
        if not page[begin:end].strip():
            continue
        size = count(page[begin:end])
        if size <= limit:
            units.append((begin, end, size))
            continue
        # An over-long sentence is split between words.
        words = [(begin + m.start(), begin + m.end()) for m in re.finditer(r"\S+", page[begin:end])]
        first = 0
        while first < len(words):
            last, total = first, 0
            while last < len(words):
                extra = count(page[words[last][0]:words[last][1]])
                if total + extra > limit and last > first:
                    break
                total, last = total + extra, last + 1
            a, b = words[first][0], words[last - 1][1]
            units.append((a, b, count(page[a:b])))
            first = last
    return units


def chunk_document(
    document: Document, count: Callable[[str], int], size: int = 350, overlap: int = 60
) -> list[Chunk]:
    """Create chunks that never cross pages and record the section they begin in."""
    chunks: list[Chunk] = []
    section = "Unlabelled"
    for page_number, page in enumerate(document.pages, start=1):
        headings = []
        offset = 0
        for line in page.split("\n"):
            match = HEADING.match(line)
            if match:
                headings.append((offset, match.group(1).title()))
            offset += len(line) + 1
        units = _units(page, count, size)
        first = 0
        while first < len(units):
            last, total = first, 0
            while last < len(units) and (total + units[last][2] <= size or last == first):
                # Start a new chunk at a heading once the current one has some substance.
                if total >= size // 6 and any(units[last][0] == h for h, _ in headings):
                    break
                total += units[last][2]
                last += 1
            start, end = units[first][0], units[last - 1][1]
            here = [name for pos, name in headings if pos <= start]
            current = here[-1] if here else section
            if current == "Unlabelled":
                inside = [name for pos, name in headings if pos < end]
                current = inside[0] if inside else current
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-p{page_number}-{start}",
                    doc_id=document.doc_id,
                    filename=document.filename,
                    page=page_number,
                    start=start,
                    end=end,
                    text=page[start:end],
                    section=current,
                    token_count=count(page[start:end]),
                    context=_table_header(page, start),
                )
            )
            if last >= len(units):
                break
            following, carried = last, 0
            starts_section = any(units[last][0] == h for h, _ in headings)
            while not starts_section and following - 1 > first:
                if carried + units[following - 1][2] > overlap:
                    break
                carried += units[following - 1][2]
                following -= 1
            first = following
        if headings:
            section = headings[-1][1]
    return chunks


def _table_header(page: str, start: int) -> str:
    marker = page.rfind(TABLE_MARKER, 0, start)
    if marker < 0 or "\n\n" in page[marker:start]:
        return ""
    lines = page[marker:].split("\n")
    header = lines[1] if len(lines) > 1 else ""
    return "" if page.find(header, marker) >= start else header
