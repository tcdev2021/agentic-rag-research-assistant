"""Handle questions that rank two papers by scores on different metrics."""

import re
from decimal import Decimal

from src.agent import evidence as checks
from src.agent.requirements import COMPARISON_DEFAULT
from src.agent.state import AgentState
from src.models.schemas import Answer, Claim

_VALUE = r"(?<![\d.])(?:100|\d{1,2})(?:\.\d+)?(?:\s*%)?(?!\d)"
_TEST_RESULT = re.compile(
    rf"\btest\s+(?P<metric>accuracy|auc|auroc|roc[- ]auc|dice|dsc|f1|iou|sensitivity|"
    rf"specificity|precision|recall)(?:\s+score)?\s*"
    rf"(?:(?:was|of|is|:|=)\s*)?(?P<value>{_VALUE})",
    re.I,
)


def is_ranking_question(question: str) -> bool:
    return bool(checks.ORDERING_TERMS.search(question) and checks.metric_families(question))


def focused_ranking(question: str, required: list[str]) -> bool:
    return bool(
        is_ranking_question(question)
        and required == [*COMPARISON_DEFAULT, "Comparability"]
        and not re.search(
            r"methods?|split|methodolog|limitations?|design|summari[sz]e", question, re.I
        )
    )


def _score(value: str) -> Decimal:
    number = Decimal(value.rstrip("%").strip())
    return number / 100 if value.endswith("%") else number


def metric_correction(state: AgentState) -> Answer | None:
    """Correct a two-score ranking only when both values match explicit test results."""
    question = state["question"]
    if len(state["selected_ids"]) != 2 or not is_ranking_question(question):
        return None
    if re.search(
        r"\b(methods?|methodology|limitations?|recommend|design|split|"
        r"review|gaps?|summari[sz]e)\b",
        question,
        re.I,
    ):
        return None
    values = {_score(v) for v in re.findall(rf"(?<![\w-]){_VALUE}(?!\w)", question)}
    if len(values) != 2 or not all(0 <= value <= 1 for value in values):
        return None
    results = {}
    for item in state["evidence"]:
        if item.level != "full text" or item.doc_id not in state["selected_ids"]:
            continue
        for match in _TEST_RESULT.finditer(item.text):
            score = _score(match["value"])
            if score not in values:
                continue
            # Avoid presenting a conditional or negated statement as an observed result.
            sentence = checks.enclosing_sentences(match[0], item.text)
            if re.search(
                r"\b(no|not|if|whether|expected|target|hypothetical|might|may)\b|\?", sentence
            ):
                continue
            metric = checks.metric_families(match["metric"])[0]
            results.setdefault((item.doc_id, metric, score), (item, match))
    if (
        len(results) != 2
        or len({key[0] for key in results}) != 2
        or len({key[1] for key in results}) != 2
        or {key[2] for key in results} != values
    ):
        return None
    claims = []
    for (_, metric, _), (item, match) in results.items():
        citation = checks.citation_from_passage(item)
        citation.quote = match[0]
        other_metric = next(key[1] for key in results if key[1] != metric)
        source = item.source[:160]
        claims.append(
            Claim(
                heading="Reported metrics",
                kind="finding",
                status="supported",
                text=f"{source} reported test {metric} of {match['value']}. "
                f"This is {metric}, not {other_metric}.",
                citations=[citation],
            )
        )
    claims.append(
        Claim(
            heading="Comparability",
            kind="interpretation",
            status="interpretation",
            text="These scores cannot establish model superiority. The studies report "
            "different metrics. Compare the same metric on a common "
            "held-out cohort with the same evaluation protocol.",
            citations=[c.citations[0] for c in claims],
        )
    )
    return Answer(
        outcome="answered",
        claims=claims,
        passages=[checks.citation_from_passage(e) for e in state["evidence"]],
    )
