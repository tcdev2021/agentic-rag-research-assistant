"""Extractive side-by-side comparison that works without a language model."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.agent.evidence import content_terms
from src.documents.chunker import HEADING
from src.retrieval.index import SKIPPED_SECTIONS, Corpus

NOT_FOUND = "Not found in retrieved evidence"
FIELDS = {
    "Study design": ("study design retrospective prospective cohort",
                     r"retrospective|prospective|study design|single[- ]cent|multi[- ]?cent"),
    "Data and sample": ("dataset sample size patients images scans",
                        r"\d[\d,]*\s+(patients|images|radiographs|scans|volumes|studies)"),
    "Split": ("train validation test split",
              r"split|held[- ]out|test set|cross[- ]validation|external"),
    "Model": ("model architecture network backbone",
              r"network|model|architecture|resnet|densenet|u-net|transformer"),
    "Baseline": ("baseline comparison", r"baseline|compared (with|against)"),
    "Metrics and results": ("results AUC accuracy Dice sensitivity specificity",
                            r"(auc|accuracy|dice|sensitivity|specificity|f1)\b[^.]{0,60}\d"),
    "Significance": ("confidence interval significance p-value",
                     r"confidence interval|\bci\b|p\s*[<=]|significan"),
    "Limitations": ("limitations bias not evaluated", r"limitation|not (evaluated|tested|assessed)|"
                    r"\bbias|cannot|no external"),
}


@dataclass(frozen=True)
class Cell:
    text: str
    page: int | None = None
    passage: str = ""


def _sentences(corpus: Corpus, doc_id: str) -> list[tuple[int, str, str]]:
    """Return (page, section, sentence) for the prose of a paper, skipping references."""
    document = corpus.documents[doc_id]
    table_lines = {" ".join(" ".join(row).split()) for page in document.tables.values()
                   for table in page for row in table}
    found, section = [], ""
    for number, page in enumerate(document.pages, start=1):
        block: list[str] = []
        lines = page.split("[Extracted table]")[0].split("\n") + [""]
        for index, line in enumerate(lines):
            heading = HEADING.match(line)
            if heading or index == len(lines) - 1:
                text = " ".join(" ".join(block).split())
                if section not in SKIPPED_SECTIONS:
                    found += [(number, section, s) for s in
                              re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if s]
                block = []
                section = heading.group(1).title() if heading else section
            elif " ".join(line.split()) not in table_lines:
                block.append(line)
    # Text before the first heading is the title block, not a statement about the study.
    labelled = [item for item in found if item[1]]
    return labelled or found


def _best_sentence(corpus: Corpus, doc_id: str, field: str, query: str, pattern: str) -> Cell:
    wanted = content_terms(query)
    best: tuple[float, int, str] | None = None
    for page, section, sentence in _sentences(corpus, doc_id):
        in_section = section.lower() == field.lower()
        if len(sentence) > 450 or not (in_section or re.search(pattern, sentence, re.IGNORECASE)):
            continue
        score = len(content_terms(sentence) & wanted) + 2 * in_section
        score += 0.5 if re.search(r"\d", sentence) else 0
        score -= 2 * (section == "Abstract")  # the body usually states it more precisely
        if best is None or score > best[0]:
            best = (score, page, sentence)
    if not best:
        return Cell(NOT_FOUND)
    _, page, sentence = best
    start = sentence[:40]
    passage = next((c.text for c in corpus.documents[doc_id].chunks
                    if c.page == page and start in " ".join(c.text.split())),
                   corpus.documents[doc_id].pages[page - 1])
    return Cell(sentence, page, passage)


def comparison_table(corpus: Corpus, doc_ids: list[str]) -> dict[str, dict[str, Cell]]:
    """Return {field: {doc_id: cell}} using verbatim sentences only."""
    return {
        name: {d: _best_sentence(corpus, d, name, query, pattern) for d in doc_ids}
        for name, (query, pattern) in FIELDS.items()
    }


def comparability_caveats(table: dict[str, dict[str, Cell]]) -> list[str]:
    caveats = [
        "Cells are sentences copied from each paper by keyword and relevance rules. They can "
        "miss context; open the passage before relying on one.",
        "Do not rank these studies unless dataset, split, endpoint and protocol all match.",
    ]
    for name in ("Data and sample", "Split", "Metrics and results"):
        texts = [c.text for c in table.get(name, {}).values()]
        if NOT_FOUND in texts:
            caveats.append(f"{name} is missing for a paper, so comparability is unknown.")
        elif len(set(texts)) > 1:
            caveats.append(f"{name} is described differently across the papers.")
    return caveats
