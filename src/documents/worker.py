"""PDF extraction, run in a separate process so time and memory can be bounded."""

from __future__ import annotations

import json
import re
import sys

TABLE_MARKER = "[Extracted table]"
_NUMBER = re.compile(r"^[-+]?\d+(?:\.\d+)?\s*(?:%|±.*)?$")
CAPTION = re.compile(r"^Table\s*(?:\d+|[IVX]+)\s*[.:|]")


def _limit_memory(megabytes: int) -> None:
    try:
        import resource

        limit = megabytes * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass  # not available on Windows or macOS; the time limit still applies


def _gutter_width(words: list[dict], mid: float) -> float:
    """Median gap across the middle. An ordinary word space there is not a column gutter."""
    lines: dict[int, list[float]] = {}
    for word in words:
        ends = lines.setdefault(round(word["bottom"] / 3), [0.0, 0.0])
        if word["x1"] <= mid + 4:
            ends[0] = max(ends[0], word["x1"])
        elif not ends[1] or word["x0"] < ends[1]:
            ends[1] = word["x0"]
    gaps = sorted(right - left for left, right in lines.values() if left and right)
    return gaps[len(gaps) // 2] if gaps else mid


def _sidebar_boxes(words: list[dict], width: float, height: float) -> list[tuple] | None:
    """Reading order for a page with a narrow margin column beside the main text."""
    starts: dict[int, int] = {}
    for word in words:
        if width * 0.2 <= word["x0"] <= width * 0.45:
            starts[round(word["x0"])] = starts.get(round(word["x0"]), 0) + 1
    if not starts:
        return None
    start, count = max(starts.items(), key=lambda item: item[1])
    edge = start - 5
    crossing = [w for w in words if w["x0"] < edge < w["x1"]]
    # A full-width title above, or running footer below, is read on its own.
    top = max((w["bottom"] for w in crossing if w["bottom"] < height * 0.35), default=0)
    bottom = min((w["top"] for w in crossing if w["top"] > height * 0.88), default=height)
    body = [w for w in words if w["top"] >= top and w["bottom"] <= bottom + 1]
    left = sum(w["x1"] <= edge for w in body)
    straddles = any(w["x0"] < edge < w["x1"] for w in body)
    if count < 12 or straddles or not 5 <= left < len(body) * 0.35:
        return None
    # Main text first, then the margin notes.
    boxes = [(edge, top, width, bottom), (0, top, edge, bottom)]
    if top:
        boxes.insert(0, (0, 0, width, top))
    if bottom < height:
        boxes.append((0, bottom, width, height))
    return boxes


def _columns(page) -> list[tuple[float, float, float, float]]:
    """Bounding boxes to read in order: the whole page, or header then two columns."""
    words = page.extract_words(x_tolerance_ratio=0.15)
    mid = page.width / 2
    if len(words) > 80:
        crossing = [w for w in words if w["x0"] < mid - 4 and w["x1"] > mid + 4]
        header = max((w["bottom"] for w in crossing if w["bottom"] < page.height * 0.3), default=0)
        body = [w for w in words if w["top"] > header]
        left = sum(w["x1"] <= mid + 4 for w in body)
        right = sum(w["x0"] >= mid - 4 for w in body)
        body_crossing = len(body) - left - right
        # A gutter: both halves are busy and almost nothing straddles the middle.
        if (body and min(left, right) > len(body) * 0.3 and body_crossing <= len(body) * 0.01
                and _gutter_width(body, mid) >= 9):
            boxes = [(0, header, mid, page.height), (mid, header, page.width, page.height)]
            if header:
                boxes.insert(0, (0, 0, page.width, header + 1))
            return boxes
        if boxes := _sidebar_boxes(words, page.width, page.height):
            return boxes
    return [(0, 0, page.width, page.height)]


def _page_text(page, boxes) -> str:
    """Extract text, reading two-column pages one column at a time."""
    if len(boxes) == 1:
        return page.extract_text(x_tolerance_ratio=0.15) or ""
    return "\n".join(
        page.within_bbox(b).extract_text(x_tolerance_ratio=0.15) or "" for b in boxes
    )


def _cell_lines(region) -> list[list[str]]:
    """Visual lines, split into cells wherever the horizontal gap is wider than a space."""
    words = region.extract_words(x_tolerance_ratio=0.15, extra_attrs=["size"])
    lines: list[list[dict]] = []
    for word in sorted(words, key=lambda w: (w["bottom"], w["x0"])):
        if lines and abs(word["bottom"] - lines[-1][0]["bottom"]) <= 3:
            lines[-1].append(word)
        else:
            lines.append([word])
    result = []
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        cells, previous = [line[0]["text"]], line[0]
        for word in line[1:]:
            if word["x0"] - previous["x1"] > max(0.6 * word["size"], 5):
                cells.append(word["text"])
            else:
                cells[-1] += " " + word["text"]
            previous = word
        result.append(cells)
    return result


def _table_block(lines: list[list[str]]) -> list[list[str]]:
    """The first run of multi-cell lines that looks like a header followed by numbers."""
    block: list[list[str]] = []
    for cells in lines:
        if len(cells) >= 2:
            block.append(cells)
        elif block:
            break
    if len(block) < 2:
        return []
    header = block[0]
    # A second header line ("w/o BN, with BN") is joined to the first, column by column.
    if (len(block) > 2 and len(block[1]) == len(header)
            and not any(_NUMBER.match(c) for c in block[0] + block[1])
            and any(_NUMBER.match(c) for c in block[2][1:])):
        header = [f"{a} {b}" for a, b in zip(header, block[1], strict=True)]
        block = [header, *block[2:]]
    width = max(len(row) for row in block[1:])
    if len(header) == width - 1:
        header = ["", *header]
    rows = [header] + [row for row in block[1:] if len(row) == width]
    numeric = sum(any(c.isdigit() for c in "".join(row[1:])) for row in rows[1:])
    return rows if len(header) == width and numeric else []


def _split_side_by_side(page, box) -> list[tuple]:
    """Cut a region where two captions share a line, so each table is read on its own."""
    words = page.within_bbox(box).extract_words(x_tolerance_ratio=0.15)
    starts = [
        (round(a["bottom"]), a["x0"], a["top"]) for a, b in zip(words, words[1:], strict=False)
        if a["text"] == "Table" and re.match(r"(?:\d+|[IVX]+)[.:|]", b["text"])
    ]
    for line, x, top in starts:
        others = [other for row, other, _ in starts if abs(row - line) <= 3 and other < x - 80]
        if others:
            x0, y0, x1, y1 = box
            upper = max(y0, top - 2)
            # The pair ends where the next caption starts; what follows is full width again.
            lower = min((t - 2 for _, _, t in starts if t > top + 20), default=y1)
            parts = [(x0, y0, x1, upper), (x0, upper, x - 6, lower), (x - 6, upper, x1, lower),
                     (x0, lower, x1, y1)]
            return [p for p in parts if p[3] - p[1] > 5]
    return []


def _captioned_tables(page, boxes, number: int) -> list[dict]:
    """Tables without ruled lines, found below (or else above) their caption."""
    found = []
    regions = []
    for box in boxes:
        regions += _split_side_by_side(page, box) or [box]
    for box in regions:
        lines = _cell_lines(page.within_bbox(box))
        for i, cells in enumerate(lines):
            caption = " ".join(cells)
            if not CAPTION.match(caption):
                continue
            below = lines[i + 1 : i + 40]
            # Skip the rest of a wrapped caption.
            while below[:3] and len(below[0]) == 1 and not CAPTION.match(below[0][0]):
                caption += " " + below[0][0]
                below = below[1:]
                if len(caption) > 500:
                    break
            rows = _table_block(below[:30])
            if not rows:
                above = []
                for previous in reversed(lines[max(0, i - 30) : i]):
                    if len(previous) < 2:
                        break
                    above.append(previous)
                rows = _table_block(above[::-1])
                if any(rows == other["rows"] for other in found):
                    rows = []  # those rows already belong to the previous caption
            if rows:
                found.append({"page": number, "caption": caption[:600], "rows": rows})
    return found


def _title_from_layout(page) -> str | None:
    """Return the largest-font line near the top of the first page, if it stands out."""
    lines = page.extract_text_lines(return_chars=True)
    sized = []
    for line in lines:
        sizes = [c["size"] for c in line["chars"]]
        if sizes and line["top"] < page.height * 0.45:
            sized.append((sum(sizes) / len(sizes), line["text"].strip()))
    if not sized:
        return None
    body = sorted(c["size"] for c in page.chars)[len(page.chars) // 2]
    largest = max(size for size, _ in sized)
    if largest < body * 1.2:
        return None
    title = " ".join(text for size, text in sized if size >= largest - 0.5)
    return title if 8 <= len(title) <= 250 else None


def extract(path: str, max_pages: int) -> dict:
    """Extract page text, tables and embedded metadata from a PDF."""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        if pdf.doc.encryption:
            return {"error": "encrypted"}
        if len(pdf.pages) > max_pages:
            return {"error": "too_many_pages", "pages": len(pdf.pages)}
        pages, tables, captioned, layout_title = [], {}, [], None
        for number, page in enumerate(pdf.pages, start=1):
            boxes = _columns(page)
            text = _page_text(page, boxes)
            captioned += _captioned_tables(page, boxes, number)
            found = []
            for table in page.extract_tables():
                rows = [[" ".join((cell or "").split()) for cell in row] for row in table]
                cells = [cell for row in rows for cell in row]
                # Axes and boxes in figures look like mostly empty tables.
                if len(rows) > 1 and len(rows[0]) > 1 and sum(map(bool, cells)) * 2 >= len(cells):
                    found.append(rows)
            if found:
                tables[number] = found
                for rows in found:
                    body = "\n".join(" | ".join(row) for row in rows)
                    text += f"\n\n{TABLE_MARKER}\n{body}"
            if number == 1 and page.chars:
                layout_title = _title_from_layout(page)
            pages.append(text)
            page.close()
        meta = {k: str(v) for k, v in (pdf.metadata or {}).items() if k in ("Title", "Author")}
    return {
        "pages": pages, "tables": tables, "captioned": captioned, "metadata": meta,
        "layout_title": layout_title,
    }


def main() -> None:
    path, max_pages, memory_mb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    _limit_memory(memory_mb)
    try:
        result = extract(path, max_pages)
    except MemoryError:
        result = {"error": "memory"}
    except Exception as exc:  # malformed input raises many different types
        name = type(exc).__name__ + repr(exc.args)
        result = {"error": "encrypted" if "Password" in name else "malformed"}
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    main()
