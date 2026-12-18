"""Regressions from the engineering audit: adaptive comparisons, conflicts, tables, scenarios."""

from conftest import FakeProvider, doc_id

from evaluation import adversarial
from src.agent.evidence import conflict_kind, verify_claim
from src.agent.graph import ResearchAgent
from src.agent.requirements import comparison_sections
from src.models.provider import ProviderError
from src.models.schemas import Citation, Claim, DraftClaim, Evidence
from src.quota import QuotaExceeded
from src.ui.exports import NOT_REPORTED, comparison_grid, grid_extras


def test_generic_comparison_keeps_the_standard_sections():
    assert comparison_sections("Compare the selected papers.") == [
        "Methods", "Data splits", "Performance", "Comparability"]


def test_reliability_question_gets_reliability_sections_not_the_generic_set():
    sections = comparison_sections("Which study is more reliable, and why?")
    assert sections[-1] == "Comparability"
    assert {"Data splits", "Bias and leakage", "Statistical evidence"} <= set(sections)
    assert "Methods" not in sections


def test_specific_question_only_asks_for_what_it_names():
    assert comparison_sections("Compare their statistical significance")[:1] == [
        "Statistical evidence"]
    assert "Reproducibility" in comparison_sections("Is the code or weights available?")


def test_different_metrics_are_not_a_contradiction():
    a = Evidence(eid="E1", doc_id="a", source="A", text="The AUC was 0.89 on a test set.")
    b = Evidence(eid="E2", doc_id="b", source="B", text="The accuracy was 94.1% on images.")
    assert conflict_kind("The studies report different numbers.", [a, b]) == "non_comparable"
    assert conflict_kind("They use different splits.", [a, a]) == "non_comparable"
    c = Evidence(eid="E3", doc_id="c", source="C", text="The AUC was 0.71 on a test set.")
    assert conflict_kind("A reports 0.89, C reports 0.71.", [a, c]) == "conflict"


def test_ranking_denials_survive_and_assertions_do_not():
    ev = {"E1": Evidence(eid="E1", doc_id="a", source="A", text="The AUC was 0.89 on the test."),
          "E2": Evidence(eid="E2", doc_id="b", source="B", text="The accuracy was 0.89 on images.")}

    def check(text, kind="finding"):
        return verify_claim(DraftClaim(text=text, evidence_ids=["E1", "E2"], kind=kind),
                            ev, {"a", "b"})[0]
    assert check("The two studies use different metrics, so no ranking is supported.").status \
        != "insufficient"
    assert check("Study A is superior to Study B.").status == "insufficient"
    assert check("Study A is superior to Study B. Study B is not superior to anything.").status \
        == "insufficient"


def claim(heading, text, *sources):
    return Claim(heading=heading, text=text, kind="finding", status="supported",
                 citations=[Citation(eid=f"E{i}", doc_id=s, source=s, page=1, passage="p")
                            for i, s in enumerate(sources, 1)])


def test_grid_distinguishes_not_reported_from_not_applicable():
    claims = [claim("Methods", "A uses X", "A"), claim("Methods", "B uses Y", "B"),
              claim("Bias and leakage", "A leaks", "A"),
              claim("Comparability", "Not comparable", "A", "B")]
    header, rows = comparison_grid(claims)
    assert header == ["Topic", "A", "B"]  # one cross-study claim: no mostly empty column
    leak = next(r for r in rows if r[0] == "Bias and leakage")
    assert leak[2] == NOT_REPORTED
    assert [c.text for c in grid_extras(claims)] == ["Not comparable"]


def test_across_column_appears_only_when_needed():
    claims = [claim("Methods", "A", "A"), claim("Methods", "B", "B"),
              claim("Methods", "both", "A", "B"), claim("Comparability", "x", "A", "B")]
    assert comparison_grid(claims)[0][-1] == "Across studies"


def test_adversarial_suite_has_no_false_negatives_or_leaks():
    result = adversarial.run()["summary"]
    assert result["total"] >= 100
    assert result["wrongly_rejected"] == 0 and result["leaked"] == 0
    assert result["invalid_quote_shown"] == 0


def test_failures_and_a_long_conversation_stay_within_budget(corpus, settings):
    ids = [doc_id(corpus, "cxr_patient")]
    history = [{"role": r, "content": f"turn {i}"} for i in range(40)
               for r in ("user", "assistant")]
    for failure in (ProviderError("quota", "rate limited"), QuotaExceeded("daily limit"),
                    ProviderError("timeout", "slow")):
        agent = ResearchAgent(corpus, FakeProvider(replies=[failure, failure, failure]))
        state = agent.run("What AUC did the model reach?", ids, history, "search_documents")
        assert state["model_calls"] <= settings.max_model_calls
        assert state["answer"].outcome in ("evidence_only", "abstained", "error", "partial")


def _verify(text, source, quote="an invented quotation"):
    ev = {"E1": Evidence(eid="E1", doc_id="a", source="A", page=1, text=source)}
    return verify_claim(DraftClaim(text=text, evidence_ids=["E1"], quote=quote), ev, {"a"})


SOURCE = ("No external validation was performed. Labels were not adjudicated.\n"
          "Images were split by patient. The threshold was chosen on the test set.")


def test_true_paraphrases_with_other_word_forms_are_not_suppressed():
    for text in ("Study A was never externally validated.", "Labels were not adjudicated.",
                 "The images were split by patient."):
        claim, needs_check = _verify(text, SOURCE)
        assert claim.status == "partial" and needs_check, (text, claim.notes)


def test_flipped_polarity_is_caught_even_when_half_the_claim_is_true():
    for text in ("External validation was performed.", "Labels were adjudicated.",
                 "Images were split by patient and external validation was performed."):
        claim, _ = _verify(text, SOURCE)
        assert claim.status == "insufficient", (text, claim.notes)


def test_a_count_of_studies_is_not_an_unsupported_number():
    ev = {"E1": Evidence(eid="E1", doc_id="a", source="A", text="The AUC was 0.89."),
          "E2": Evidence(eid="E2", doc_id="b", source="B", text="The accuracy was 94.1%.")}
    claim, _ = verify_claim(DraftClaim(
        text="The two studies report different metrics, so they are not comparable.",
        evidence_ids=["E1", "E2"]), ev, {"a", "b"})
    assert claim.status != "insufficient"


def test_reliability_preserves_explicit_dimensions():
    headings = comparison_sections(
        "Compare methodology, performance, limitations and reliability.")
    assert {"Methods", "Performance", "Limitations", "Reliability"} <= set(headings)
    assert comparison_sections("Compare confidence intervals") == [
        "Statistical evidence", "Comparability"]
