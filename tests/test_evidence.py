from src.agent.evidence import is_close_paraphrase, verify_claim
from src.models.schemas import DraftClaim, Evidence

TABLE = [["Model", "AUC", "Sensitivity"], ["DenseNet-121", "0.89", "0.82"],
         ["Histogram baseline", "0.68", "0.61"]]
TEXT = ("Results table\n[Extracted table]\nModel | AUC | Sensitivity\n"
        "DenseNet-121 | 0.89 | 0.82\nHistogram baseline | 0.68 | 0.61")
EV = {
    "E1": Evidence(eid="E1", doc_id="a", source="A", page=2, text=TEXT, tables=[TABLE]),
    "E2": Evidence(eid="E2", doc_id="b", source="B", page=1,
                   text="The ResNet accuracy was 94.1% on 1,160 images."),
    "E3": Evidence(eid="E3", doc_id="m", source="M", text="Title: Lung study. Year: 2024.",
                   level="metadata only"),
}


def check(text, ids=("E2",), quote="", kind="finding", selected=("a", "b", "m")):
    return verify_claim(DraftClaim(text=text, evidence_ids=list(ids), quote=quote, kind=kind),
                        EV, set(selected))


def test_invalid_citations():
    assert check("Accuracy was 94.1%.", ["E9"])[0].status == "insufficient"
    assert check("Accuracy was 94.1%.", [])[0].status == "insufficient"
    assert check("Accuracy was 94.1%.", selected=("a",))[0].status == "insufficient"
    claim, _ = check("Accuracy was 94.1%.", quote="The accuracy reached a record high")
    assert "quotation" in claim.notes[0]


def test_wrong_numbers_and_units():
    assert check("The ResNet accuracy was 96.0% on images.")[0].status == "insufficient"
    assert check("The ResNet accuracy used 1,160 patients.")[0].status == "insufficient"
    good, _ = check("The ResNet accuracy was 94.1% on 1160 images.",
                    quote="The ResNet accuracy was 94.1% on 1,160 images.")
    assert good.status == "supported"


def test_table_row_and_column_attribution():
    assert check("The DenseNet-121 AUC was 0.68.", ["E1"])[0].status == "insufficient"
    assert check("The DenseNet-121 sensitivity was 0.89.", ["E1"])[0].status == "insufficient"
    assert check("The DenseNet-121 AUC was 0.89.", ["E1"])[0].status == "partial"
    assert check("The histogram baseline AUC was 0.68.", ["E1"])[0].status == "partial"


def test_negation_and_swaps_are_not_close_paraphrases():
    assert not is_close_paraphrase("The model was externally validated.",
                                   "The model was not externally validated.")
    assert not is_close_paraphrase("Baseline scored 0.81 and model 0.74.",
                                   "Model scored 0.81 and baseline 0.74.")


def test_incompatible_ranking_and_novelty():
    claim, _ = check("Model A outperforms model B.", ["E1", "E2"], kind="interpretation")
    assert claim.status == "insufficient" and "ranking" in claim.notes[0]
    assert check("This is the first ever study of accuracy.")[0].status == "insufficient"


def test_metadata_cannot_support_experiments():
    claim, _ = check("The lung study used a ResNet on 500 scans.", ["E3"])
    assert claim.status == "insufficient"


def test_interpretation_is_labelled():
    claim, needs = check("Testing elsewhere would be a sensible next experiment.",
                         kind="proposal")
    assert claim.status == "interpretation" and not needs


def test_quote_fragment_cannot_drop_a_negation():
    text = "The model was not externally validated on data from other hospitals."
    ev = {"E1": Evidence(eid="E1", doc_id="a", source="A", page=1, text=text)}
    draft = DraftClaim(text="Externally validated on data from other hospitals.",
                       evidence_ids=["E1"],
                       quote="externally validated on data from other hospitals")
    claim, needs_check = verify_claim(draft, ev, {"a"})
    assert claim.status == "partial" and needs_check


def test_value_from_another_table_row_is_rejected_despite_prose():
    text = "The DenseNet-121 achieved a test AUC of 0.89, well above chance.\n" + TEXT
    ev = {"E1": Evidence(eid="E1", doc_id="a", source="A", page=2, text=text, tables=[TABLE])}
    draft = DraftClaim(text="The histogram baseline achieved a test AUC of 0.89.",
                       evidence_ids=["E1"])
    assert verify_claim(draft, ev, {"a"})[0].status == "insufficient"


def test_research_question_and_scope_changes_require_review():
    claim = "The model improved accuracy."
    for passage in (
        "We tested whether the model improved accuracy.",
        "The baseline model improved accuracy.",
        "The model improved accuracy in adults.",
        "The model improved accuracy?",
    ):
        source = Evidence(eid="E1", doc_id="a", source="Study", text=passage, page=1)
        draft = DraftClaim(text=claim, quote=passage, evidence_ids=["E1"], kind="finding")
        result, pending = verify_claim(draft, {"E1": source}, {"a"})
        assert result.status == "partial" and pending
