# What the checks cover

Run `python scripts/verify.py` from an environment with the development dependencies.
The script checks installed packages, runs Ruff and pytest, exercises the verification
rules, then starts Streamlit and checks its health endpoint.

## Three mistakes worth testing

- **A quote can reverse a result.** If a model replaces “not” with an ellipsis, the remaining
  words may still appear in the source. Citeluma requires a contiguous match after text
  normalization. It discards an unmatched quote and checks the claim separately against
  the evidence. See [quotation tests](../tests/test_quote_verification.py).
- **A comparison can miss the question.** Asking about reliability used to displace
  explicitly requested sections. [Section selection](../src/agent/requirements.py) now
  keeps those sections before adding optional context.
- **Different measurements can look like a conflict.** Accuracy and AUC can differ without
  contradicting one another. [Regression tests](../tests/test_audit_regressions.py) cover
  how the app handles these comparisons.

## Offline evidence

The offline suite has 170 passing tests. A separate [scenario runner](../evaluation/adversarial.py)
applies 22 case types to nine fictional domains. The stored runs went from
[162 expected outcomes](audit/adversarial_before.json) to [198](audit/adversarial_after.json)
out of 198 scenarios.

The cases were developed alongside the fixes. A case can pass by deferring a decision to
the model. For example, 38 difficult negative cases remained pending in the later run.
The runner cannot tell whether a live model would reject them.

## Live checks

Run `python scripts/verify.py --live` to add the [five integration tests](../tests/live/test_live.py).
They check local embedding retrieval, a cited answer, comparison coverage, OpenAlex search
and a Crossref lookup. The two Groq questions use fictional papers and can consume up to
eight model calls. Read the skipped-test count if a service is unavailable.

All five passed on Windows before the code cleanup. The comparison test checks that both
studies are cited under the requested headings. It cannot establish that the reasoning
is sound. General answer accuracy still needs independent review.

See [retrieval evaluation](../evaluation/README.md) for the separate experiment on published papers.
