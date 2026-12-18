"""Invalid model quotations must never be shown, and must never hide a correct paraphrase."""

import json

from conftest import FakeProvider, doc_id

from src.agent.evidence import normalize, quote_offset, verify_claim
from src.agent.graph import ResearchAgent
from src.models.schemas import DraftClaim, Evidence

METHODS_A = ("The classifier was a DenseNet-121 network initialised with ImageNet weights. "
             "Training used the Adam optimizer with a learning rate of 0.0001 for 30 epochs and "
             "binary cross-entropy loss. The baseline was logistic regression on image-intensity "
             "histograms. Splits were made at the patient-level, so images from one patient "
             "stayed in a single split.")
LIMITS_A = ("No external validation was performed. Labels came from radiology reports and were "
            "not adjudicated. Performance in children was not evaluated.")
SPLIT_B = ("The image-level split may leak patient information and inflate accuracy. "
           "External testing was not performed.")
EV = {
    "E1": Evidence(eid="E1", doc_id="a", source="A", page=2, text=METHODS_A + " " + LIMITS_A),
    "E2": Evidence(eid="E2", doc_id="b", source="B", page=3, text=SPLIT_B),
}


def run(text, quote="", ids=("E1",)):
    return verify_claim(DraftClaim(text=text, evidence_ids=list(ids), quote=quote), EV,
                        {"a", "b"})


def shown_quotes(claim):
    return [c.quote for c in claim.citations if c.quote]


def test_unicode_hyphens_match_the_source():
    assert normalize("DenseNet\u2011121") == normalize("DenseNet-121")
    assert quote_offset("a DenseNet\u2011121 network initialised with ImageNet weights", METHODS_A)
    assert not quote_offset("patient\u2010level \u2026 single split", METHODS_A)


def test_ellipsis_cannot_reorder_or_alter_words():
    assert not quote_offset("single split \u2026 patient level", METHODS_A)
    assert not quote_offset("Adam optimizer with a learning rate of 0.001", METHODS_A)


def test_non_breaking_hyphen_claim_is_verified_with_its_quote():
    claim, _ = run("Teaching Study A employed a patient\u2011level split.",
                   quote="Splits were made at the patient\u2011level")
    assert claim.status != "insufficient" and shown_quotes(claim)


def test_invented_quote_is_discarded_but_true_paraphrase_survives():
    claim, needs_check = run(
        "Teaching Study A's limitations include lack of external validation, non-adjudicated "
        "labels and no evaluation in children.",
        quote="The authors acknowledge no external validation, unadjudicated labels")
    assert claim.status == "partial" and needs_check
    assert shown_quotes(claim) == []
    assert any("discarded" in n for n in claim.notes)


def test_invented_quote_with_wrong_number_is_suppressed():
    claim, _ = run("Study A trained for 50 epochs with Adam.", quote="trained for fifty epochs")
    assert claim.status == "insufficient" and not shown_quotes(claim)


def test_invented_quote_cannot_flip_a_negation():
    claim, needs_check = run("Study A was externally validated.",
                             quote="Study A underwent a full external validation")
    assert claim.status == "insufficient" and not needs_check
    claim, _ = run("Study B used an image-level split and external testing was performed.",
                   quote="B performed external testing on the image-level split", ids=("E2",))
    assert claim.status == "insufficient"


def test_invented_quote_on_an_unrelated_claim_is_suppressed():
    claim, _ = run("Study A used a transformer pretrained on text.",
                   quote="a transformer pretrained on text corpora")
    assert claim.status == "insufficient"


def comparison_reply(evidence):
    def pick(study, word):
        return next(i["id"] for i in evidence["EVIDENCE"]
                    if study in i["source"] and word in i["text"])

    a, b = pick("Study A", "Adam"), pick("Study B", "stochastic")
    a_result, b_result = pick("Study A", "AUC of 0.89"), pick("Study B", "94.1")
    a_split = pick("Study A", "split by patient")
    b_split = pick("Study B", "split at random")
    return {"claims": [
        {"heading": "Methods",
         "text": "Teaching Study A used a DenseNet\u2011121 network initialized with ImageNet "
                 "weights, trained with Adam for 30 epochs.",
         "evidence_ids": [a], "quote": "DenseNet\u2011121 trained with the Adam optimiser"},
        {"heading": "Methods", "text": "Teaching Study B used ResNet-50 trained with SGD.",
         "evidence_ids": [b], "quote": "ResNet-50 trained with SGD for 50 epochs"},
        {"heading": "Data splits",
         "text": "Teaching Study A used a patient\u2011level split.", "evidence_ids": [a_split],
         "quote": "split by patient\u2011level into groups"},
        {"heading": "Data splits",
         "text": "Teaching Study B split images at random, so the same patient could appear "
                 "in both sets.", "evidence_ids": [b_split], "quote": "image\u2011level leakage"},
        {"heading": "Performance",
         "text": "Study A reported an AUC of 0.89 and Study B an accuracy of 94.1%.",
         "evidence_ids": [a_result, b_result]},
        {"heading": "Comparability",
         "text": "The studies use different splits and metrics, so no ranking is supported.",
         "kind": "interpretation", "evidence_ids": [a_result, b_result]},
    ], "not_found": [], "caveats": [], "conflicts": []}


def test_comparison_of_studies_a_and_b_keeps_true_findings_within_budget(corpus, settings):
    ids = [doc_id(corpus, "cxr_patient"), doc_id(corpus, "cxr_image")]
    verdicts = {"verdicts": [{"index": i, "verdict": "supported"} for i in range(8)]}

    class Scripted(FakeProvider):
        def complete_json(self, system, user, max_tokens, timeout):
            if user.startswith("["):
                self.prompts.append((system, user))
                from src.models.provider import ModelReply
                return ModelReply(text=json.dumps(verdicts), tokens=10)
            return super().complete_json(system, user, max_tokens, timeout)

    provider = Scripted(replies=[comparison_reply])
    agent = ResearchAgent(corpus, provider)
    state = agent.run("Compare the selected papers.", ids, None, "compare_papers")
    answer = state["answer"]
    assert state["model_calls"] <= settings.max_model_calls
    headings = {c.heading for c in answer.claims if c.status != "insufficient"}
    assert {"Methods", "Data splits", "Performance", "Comparability"} <= headings
    cited = {c.doc_id for claim in answer.claims for c in claim.citations}
    assert set(ids) <= cited
    for claim in answer.claims:
        for citation in claim.citations:
            assert "Adam optimiser" not in citation.quote
            assert "leaks" not in citation.quote
    assert not any("Comparison gap" in note for note in answer.caveats)


def test_the_five_reported_claims_are_no_longer_suppressed(corpus):
    """Exact claims from the failed run, each with a quotation that does not match."""
    by_text = {}
    for doc in corpus.documents.values():
        for chunk in corpus.chunks([doc.doc_id]):
            by_text[(doc.filename, "Data" if "Data and" in chunk.text[:30] else
                     next(k for k in ("Methods", "Limitations", "Results", "Abstract", "Teaching")
                          if k in chunk.text[:60]))] = (doc.doc_id, chunk)
    a, b = "fictional_cxr_patient_split.pdf", "fictional_cxr_image_split.pdf"
    evidence = {}
    for n, (key, (did, chunk)) in enumerate(by_text.items(), 1):
        evidence[key] = Evidence(eid=f"E{n}", doc_id=did, source=key[0], page=1, text=chunk.text)
    table = {e.eid: e for e in evidence.values()}
    selected = set(corpus.documents)
    cases = [
        ("Teaching Study A used a DenseNet\u2011121 network initialized with ImageNet weights, "
         "trained with Adam optimizer (learning rate 0.0001) for 30 epochs using binary "
         "cross\u2011entropy loss, and compared against a logistic regression baseline on "
         "image\u2011intensity histograms.", evidence[(a, "Methods")]),
        ("Teaching Study A employed a patient\u2011level split, ensuring that images from the "
         "same patient were confined to a single split.", evidence[(a, "Data")]),
        ("Teaching Study B used an image\u2011level split, which may allow images from the same "
         "patient to appear in both training and test sets.", evidence[(b, "Data")]),
        ("Teaching Study A's limitations include lack of external validation, non\u2011adjudicated "
         "labels, no evaluation in children, and unavailable code and weights.",
         evidence[(a, "Limitations")]),
    ]
    for text, source in cases[:3]:
        draft = DraftClaim(text=text, evidence_ids=[source.eid], quote="an invented quotation")
        claim, needs_check = verify_claim(draft, table, selected)
        assert claim.status == "partial" and needs_check, (text, claim.notes)
        assert not shown_quotes(claim)
    # "unavailable code and weights" is not in the passage: the verifier must decide it.
    draft = DraftClaim(text=cases[3][0], evidence_ids=[cases[3][1].eid],
                       quote="an invented quotation")
    claim, needs_check = verify_claim(draft, table, selected)
    assert claim.status == "partial" and needs_check and not shown_quotes(claim)


def test_omitted_negation_cannot_be_auto_supported():
    text = "External testing was … performed."
    claim, _ = run(text, quote=text, ids=("E2",))
    assert claim.status == "insufficient"
    assert not shown_quotes(claim)
