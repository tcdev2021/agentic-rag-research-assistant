"""Track the parts of an analytical answer through generation and verification."""

import re

REVIEW = ["Strengths", "Major weaknesses", "Minor weaknesses", "Improvements",
          "Publication recommendation"]


# Question wording -> the comparison dimensions it asks about, in presentation order.
DIMENSIONS = [
    ("Objectives", r"objective|aim\b|aims\b|goal|purpose|motivation"),
    ("Methods", r"method|model|architecture|training|approach|design|algorithm|baseline"),
    ("Datasets", r"dataset|cohort|sample size|population|participants"),
    ("Data splits", r"split|leak|train(?:ing)?[/ -]test|held[- ]out|validation set"),
    ("Performance", r"performance|result|metric|accuracy|auc|dice|f1|score|outperform|"
                    r"effective|better|best"),
    ("Statistical evidence", r"signific|confidence|p-value|uncertaint|variance|error bar"),
    ("Bias and leakage", r"bias|leak|confound|contaminat"),
    ("Generalizability", r"generali[sz]|external|transfer|robust"),
    ("Reproducibility", r"reproduc|code|weights|availab|open[- ]source|replicat"),
    ("Limitations", r"limitation|weakness|strength|shortcoming|drawback"),
]
_RELIABILITY = ["Data splits", "Bias and leakage", "Statistical evidence", "Generalizability",
                "Reproducibility"]
COMPARISON_DEFAULT = ["Methods", "Data splits", "Performance"]


def comparison_sections(question: str) -> list[str]:
    """Sections for a comparison, chosen from what the question asks about.

    A generic request gets the standard set. A reliability or trust question gets the headings
    that bear on how far the results can be trusted. Comparability always closes the answer."""
    q = question.casefold()
    chosen = [name for name, pattern in DIMENSIONS if re.search(pattern, q)]
    reliability = re.search(r"reliab|trust|credib|\bvalidity\b|dependab|how confident", q)
    if reliability:
        # Explicit dimensions take priority over optional context.
        chosen += ["Reliability"]
        for name in _RELIABILITY:
            if name not in chosen and len(chosen) < 7:
                chosen.append(name)
    if re.search(r"(?i)\b(all|every|full|complete|comprehensive)\b", q) and len(chosen) < 3:
        chosen = list(dict.fromkeys(COMPARISON_DEFAULT + chosen))
    if not chosen:
        chosen = list(COMPARISON_DEFAULT)
    ordered = [name for name, _ in DIMENSIONS if name in chosen]
    ordered += [n for n in chosen if n not in ordered]
    return list(dict.fromkeys(ordered)) + ["Comparability"]


def sections(question: str, tools: list[str]) -> list[str]:
    required = []
    if "review_paper" in tools:
        required.extend(REVIEW)
    if "identify_research_gaps" in tools:
        match = re.search(r"\b(one|two|three|[1-3]) (?:meaningful )?(?:research )?gaps?", question,
                          re.I)
        count = {"one": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3}
        n = count[match[1].lower()] if match else 3
        for i in range(1, n + 1):
            required.extend(f"Gap {i} — {field}" for field in
                            ("Limitation", "Question", "Method", "Contribution"))
    if "compare_papers" in tools:
        required.extend(comparison_sections(question))
    if re.search(r"\b(improve|improvements|redesign)\b", question, re.I):
        if re.search(r"\bwhy\b", question, re.I):
            required.append("Explanation")
        required.append("Improvements")
    return list(dict.fromkeys(required))


def missing(required, claims):
    present = {c.heading.casefold().strip().replace("—", "-").replace("–", "-")
               for c in claims if c.text.strip() and getattr(c, "evidence_ids", True)}
    return [name for name in required if name.casefold().replace("—", "-") not in present]


def uncovered_studies(required, claims, evidence, selected) -> list[str]:
    """Selected studies that no claim cites, and a Comparability claim that cites only one.

    Only applies to comparisons (they carry a Comparability heading) of two or more studies."""
    if "Comparability" not in required or len(selected) < 2:
        return []
    docs = {e.eid: e.doc_id for e in evidence}

    def cited(subset):
        found = set()
        for c in subset:
            found |= {docs[i] for i in getattr(c, "evidence_ids", []) if i in docs}
            found |= {x.doc_id for x in getattr(c, "citations", [])}
        return found

    covered = cited(claims)
    problems = [doc_id for doc_id in selected if doc_id not in covered]
    comparability = [c for c in claims if c.heading.casefold().strip() == "comparability"]
    if comparability and len(cited(comparability) & set(selected)) < 2:
        problems.append("Comparability")
    return problems


def quality(required, claims) -> list[str]:
    """Content problems that a heading check would miss."""
    problems = []
    for claim in claims:
        heading = claim.heading.casefold().replace("—", "-").replace("–", "-")
        text = claim.text
        if heading.startswith("gap") and heading.endswith("question") and "?" not in text:
            problems.append(f"{claim.heading}: not phrased as a research question.")
        if heading.startswith("gap") and heading.endswith("method") and not (
            re.search(r"(?i)compar|versus|\bvs\b|against|baseline|control|ablation", text)
            and re.search(r"(?i)accuracy|auc|dice|f1|iou|error|sensitivity|specificity|precision|"
                          r"recall|metric|score|time|rate|loss|measure", text)
        ):
            problems.append(f"{claim.heading}: name a comparator and a metric.")
        if heading == "publication recommendation" and not (
            re.search(r"(?i)accept|reject|minor revision|major revision|revis", text)
            and len(text.split()) >= 10
        ):
            problems.append("Publication recommendation: give a decision and its reason.")
    return problems if required else []
