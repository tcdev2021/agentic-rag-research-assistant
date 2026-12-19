"""LangChain tool definitions. Retrieval tools share one set of functions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from src.models.schemas import (
    AcademicSearchArgs,
    CompareArgs,
    DoiArgs,
    Evidence,
    PapersArgs,
    SearchArgs,
)
from src.retrieval.index import Corpus, Hit

FACETS = {
    "summarize_paper": {
        "Motivation": ("motivation background problem", ("Introduction", "Background", "Abstract")),
        "Objectives": ("objective aim we investigate", ("Introduction", "Abstract")),
        "Methods": ("method model architecture training",
                    ("Methods", "Method", "Materials And Methods", "Methodology")),
        "Data": ("dataset patients images split",
                 ("Data", "Dataset", "Datasets", "Data And Preprocessing")),
        "Results": ("results performance table", ("Results", "Result")),
        "Limitations": ("limitations bias not evaluated", ("Limitations", "Discussion")),
        "Conclusions": ("conclusion we conclude", ("Conclusion", "Conclusions")),
    },
    "analyze_methodology": {
        "Preprocessing": ("preprocessing resized normalized augmentation excluded",
                          ("Data And Preprocessing", "Data")),
        "Models": ("model architecture network backbone baseline", ("Methods", "Method")),
        "Training": ("training optimizer learning rate epochs loss", ("Training", "Methods")),
        "Evaluation": ("evaluation metric test split confidence interval", ("Evaluation",)),
        "Reproducibility": ("code available seed weights software reproducibility", ()),
    },
    "extract_results": {
        "Datasets and splits": ("dataset sample size patients images split",
                                ("Data", "Dataset", "Data And Preprocessing")),
        "Metrics": ("results accuracy AUC Dice sensitivity specificity table", ("Results",)),
        "Baselines": ("baseline comparison", ("Results", "Methods")),
        "Significance": ("confidence interval p-value significance", ("Results",)),
    },
    "compare_papers": {
        "Findings": ("results performance", ("Results",)),
        "Design and data": ("study design dataset split", ("Data", "Methods")),
        "Data splits": ("dataset sample size patients images split train test",
                        ("Data", "Dataset", "Data And Preprocessing")),
        "Limitations": ("limitations bias", ("Limitations", "Discussion")),
    },
    "review_paper": {
        "Design": ("study design split leakage retrospective", ("Methods", "Data")),
        "Controls": ("baseline control ablation comparison", ("Results", "Methods")),
        "Bias": ("bias excluded limitations", ("Limitations", "Discussion")),
        "Reproducibility": ("code weights available seed software", ("Limitations", "Discussion")),
    },
    "identify_research_gaps": {
        "Limitations": ("limitations not evaluated", ("Limitations", "Discussion")),
        "Future work": ("future work should", ("Conclusion", "Conclusions", "Discussion")),
    },
    "generate_literature_review": {
        "Findings": ("results performance", ("Results", "Abstract")),
        "Methods": ("methods data", ("Methods", "Data")),
        "Limitations": ("limitations", ("Limitations", "Discussion")),
    },
}

_DESCRIPTIONS = {
    "search_documents": ("Find passages answering a specific question.", SearchArgs),
    "inspect_evidence": ("Show the exact passages behind a statement.", SearchArgs),
    "summarize_paper": ("Summarise motivation through conclusions.", PapersArgs),
    "analyze_methodology": ("Analyse preprocessing, models, training, evaluation.", PapersArgs),
    "extract_results": ("Extract datasets, splits, baselines, metrics, units.", PapersArgs),
    "compare_papers": ("Compare findings, limitations and comparability.", CompareArgs),
    "identify_research_gaps": ("Propose scoped hypotheses and experiments.", PapersArgs),
    "review_paper": ("Critique design, bias, controls, reproducibility.", PapersArgs),
    "generate_literature_review": ("Cited synthesis across the papers.", PapersArgs),
    "search_academic_papers": ("Propose an external literature search.", AcademicSearchArgs),
    "lookup_doi": ("Propose a DOI metadata lookup.", DoiArgs),
}
EXTERNAL_TOOLS = {"search_academic_papers", "lookup_doi"}
TOOL_NAMES = tuple(_DESCRIPTIONS)


@dataclass
class ToolResult:
    hits: list[Hit] = field(default_factory=list)
    missing: dict[str, list[str]] = field(default_factory=dict)
    proposal: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict


def run_tool(call: ToolCall, corpus: Corpus, selected: list[str]) -> ToolResult:
    """Execute a validated call. External tools only propose a query for the user to send."""
    if call.name == "search_academic_papers":
        return ToolResult(proposal={"type": "search", "value": call.args["query"]})
    if call.name == "lookup_doi":
        return ToolResult(proposal={"type": "doi", "value": call.args["doi"]})
    doc_ids = call.args.get("doc_ids") or selected
    if call.name in ("search_documents", "inspect_evidence"):
        query = call.args["query"]
        if len(doc_ids) > 1 and re.search(r"(?i)\b(each|both|compare|all|studies|papers)\b", query):
            per_doc = max(2, corpus.settings.max_k // len(doc_ids))
            return ToolResult(hits=corpus.balanced_search(query, doc_ids, per_doc))
        return ToolResult(hits=corpus.search(query, doc_ids))
    facets = FACETS[call.name]
    focus = call.args.get("focus", "")
    if focus:
        facets = {"Focus": (focus, ()), **facets}
    hits, missing = corpus.facet_search(facets, doc_ids)
    return ToolResult(hits=hits, missing=missing)


def build_tools(corpus: Corpus, selected: list[str]) -> list[StructuredTool]:
    """Tool objects with distinct schemas, bound to this session's selection."""

    def make(name: str, description: str, schema) -> StructuredTool:
        def call(**kwargs) -> str:
            result = run_tool(validate_call(name, kwargs, selected), corpus, selected)
            return "\n".join(h.chunk.chunk_id for h in result.hits) or str(result.proposal)

        return StructuredTool.from_function(
            func=call, name=name, description=description, args_schema=schema
        )

    return [make(name, *spec) for name, spec in _DESCRIPTIONS.items()]


def validate_call(name: str, args: dict, selected: list[str]) -> ToolCall:
    """Check the tool name, argument schema and that every ID is selected."""
    if name not in _DESCRIPTIONS:
        raise ValueError(f"Unknown tool: {name[:40]}")
    try:
        parsed = _DESCRIPTIONS[name][1].model_validate(args).model_dump()
    except ValidationError as exc:
        raise ValueError(f"Invalid arguments for {name}") from exc
    if set(parsed.get("doc_ids", [])) - set(selected):
        raise ValueError(f"{name} referred to a document that is not selected")
    if name == "compare_papers" and len(parsed["doc_ids"] or selected) < 2:
        raise ValueError("compare_papers needs at least two documents")
    return ToolCall(name, parsed)


def _shorten(text: str, start: int, limit: int, corpus: Corpus) -> str:
    """An exact substring from ``start``, cut at a sentence end within ``limit`` tokens."""
    body = text[start:]
    if corpus.count_tokens(body) <= limit:
        return body
    best = ""
    for match in re.finditer(r"[.!?](?=\s|$)|\n", body):
        if corpus.count_tokens(body[: match.end()]) > limit:
            break
        best = body[: match.end()]
    return (best or body[: limit * 3]).rstrip()


def to_evidence(hits: list[Hit], corpus: Corpus, token_budget: int,
                extra: list[Evidence] | None = None) -> list[Evidence]:
    """Assign evidence IDs in code and stay within the context budget.

    Facet retrieval (summaries, critiques and so on) shortens passages so that every
    section and paper keeps a place, instead of dropping whichever came last.
    """
    unique = list({h.chunk.chunk_id: h for h in reversed(hits)}.values())[::-1]
    share = 0
    if any(h.facets for h in unique) and sum(h.chunk.token_count + 20 for h in unique) > (
        token_budget
    ):
        share = max(60, token_budget // len(unique) - 20)
    items: list[Evidence] = []
    used = 0
    for hit in unique:
        chunk = hit.chunk
        document = corpus.documents.get(chunk.doc_id)
        if not document:
            continue
        text = _shorten(chunk.text, hit.anchor, share, corpus) if share else chunk.text
        cost = (corpus.count_tokens(text) if share else chunk.token_count) + 20
        if used + cost > token_budget:
            continue
        used += cost
        tables = [
            t for t in document.tables.get(chunk.page, [])
            if any(" | ".join(row) in text for row in t[1:])
        ]
        items.append(Evidence(
            eid=f"E{len(items) + 1}", doc_id=chunk.doc_id, source=document.label, page=chunk.page,
            text=text, chunk_id=chunk.chunk_id, tables=tables, context=chunk.context,
            shortened=text != chunk.text,
        ))
    for record in extra or []:
        cost = corpus.count_tokens(record.text) + 20
        if used + cost <= token_budget:
            used += cost
            items.append(record.model_copy(update={"eid": f"E{len(items) + 1}"}))
    return items
