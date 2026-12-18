"""Download the openly licensed evaluation papers and check each file's hash.

    python -m evaluation.fetch_papers
"""

from __future__ import annotations

import hashlib
import json

import httpx

from src.config import ROOT

FOLDER = ROOT / "evaluation" / "papers"


def main() -> None:
    target = FOLDER / "pdfs"
    target.mkdir(exist_ok=True)
    failures = 0
    for paper in json.loads((FOLDER / "manifest.json").read_text(encoding="utf-8")):
        path = target / paper["file"]
        if not path.exists():
            response = httpx.get(paper["url"], timeout=30, follow_redirects=False)
            response.raise_for_status()
            path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != paper["sha256"]:
            failures += 1
            print(f"HASH MISMATCH {paper['file']}: the published file changed")
    print(f"Papers ready in {target.relative_to(ROOT)}; {failures} mismatch(es)")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
