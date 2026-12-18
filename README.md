# Citeluma

**Agentic RAG Research Assistant** · Discover. Analyze. Verify.

One paper reports 94.1% accuracy. Another reports an AUC of 0.89. Which model performed better?

Those two numbers alone can’t tell us. I built Citeluma to make it easier to check what each
paper measured, how the authors split their data, and where they reported the result.
You can try this comparison with the two fictional pneumonia studies included in the app.

[Tapas Chandra Dev](https://tcdev.vercel.app/) · [Evaluation](evaluation/README.md) · [Interface](docs/interface.md) · [Limitations](docs/limitations.md) · [Third-party credits](THIRD_PARTY.md)

![Citeluma home](docs/screenshots/1-home-desktop.png)

[View a cited answer from a synthetic PDF](docs/screenshots/2-cited-answer-desktop.png) · [Mobile layout](docs/screenshots/1-home-mobile.png)

## Try it locally

Use Python 3.12. On Windows, run these commands in PowerShell from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux or macOS, use the following commands. Skip the CPU wheel command on macOS.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Choose **Try Sample Papers**. Search for *What was the test AUC of the DenseNet-121?*
Open the passage from Teaching Study A, page 2, and check the reported value of 0.89.

For a comparison, select studies A and B. Look at the data splits. Study A keeps each
patient in a single group. Study B splits by image, so the same patient could appear in
training and testing. That risk matters even before you compare the metrics.

Use **Reset session** before switching to your own PDFs. The default workspace holds
five English text PDFs, up to 10 MB each and 150 pages combined.

### Optional services

Without a key, start with evidence search, paper comparison and exports. BGE downloads on
first use. If it is unavailable, the app falls back to keyword retrieval. To use generated
answers, copy [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) to
`.streamlit/secrets.toml`, uncomment the relevant entries, enter your own values and restart.
The same names work as environment variables.

| Setting | Purpose |
| --- | --- |
| GROQ_API_KEY | Enables generation after consent |
| OPENALEX_API_KEY | Academic search allowance |
| CROSSREF_MAILTO | Contact for DOI lookups |
| CITELUMA_REPOSITORY_URL | Optional About link |
| CITELUMA_KEYWORD_ONLY | Set to 1 to skip model loading |

Never commit secrets. With consent, selected text, questions and limited history go to Groq.
Discovery requests send search terms or identifiers to external services. Avoid sensitive
documents, patient data and unpublished manuscripts. The application has no user accounts.

## How a question moves through the code

| Step | What happens | Start here |
| --- | --- | --- |
| Read | Extract text and tables from the PDF and keep each passage’s page number. | [PDF parser](src/documents/parser.py) |
| Route | Use rules for clear requests and let the model select tools for ambiguous ones. | [Routing](src/agent/routing.py) |
| Search | Search each part of the question separately. Combine keyword and vector rankings using reciprocal rank fusion. | [Retrieval](src/retrieval/index.py) |
| Compare | Check whether the two reported scores refer to different metrics before attempting a ranking. | [Metric checks](src/agent/ranking.py) |
| Verify | Check citations, numbers, units and wording against the retrieved passages. Send paraphrases that need review to a second model call when available. | [Evidence checks](src/agent/evidence.py) |

[ResearchAgent](src/agent/graph.py) coordinates these steps with LangGraph. It can rewrite a
weak search once and make one targeted attempt to fill missing parts of an answer. Each
request has a budget of four model calls. Open the cited passage to check any claim marked
**Supported**, especially when a conclusion depends on a condition or a caveat.

## Retrieval results

The evaluation set contains 60 questions about 13 software papers. The table covers the
42 answerable questions in the evaluation split. Recall@5 measures the share of reference
passages found in the first five results. MRR rewards finding the first match earlier.

| Search | Recall@5 | MRR |
| --- | ---: | ---: |
| BM25 | 0.9405 | 0.8659 |
| BM25 + BGE | 0.9405 | 0.8183 |
| BM25 + MiniLM | 0.9167 | 0.8063 |

BM25 alone ranked the first match highest on average. Adding BGE tied its recall.
Splitting questions into planned searches did not improve recall in this experiment.

These figures measure retrieval only. The questions were AI-generated, lacked independent
human review and were revisited during development. See the [full results and reproduction
steps](evaluation/README.md) for all six configurations, including failures.

## Verification and deployment

Run `python scripts/verify.py` in the active environment for dependency checks, lint,
offline tests and Streamlit startup. Use `python scripts/verify.py --live` to opt into
external checks and model loading. Review skipped tests, especially when a key is missing.
The live run can consume API quota, including up to eight Groq calls across two questions.

The [verification notes](docs/ENGINEERING_AUDIT.md) describe the offline tests, the
synthetic cases and the separate Windows run against live services.

For Streamlit Community Cloud, select the repository root, entry point `app.py` and Python
3.12. Configure secrets in the host dashboard. Test memory, cold starts and concurrent sessions
before sharing a URL. Rate limits reset on process restart. Public hosting needs persistent
abuse controls. No hosted deployment has been verified.

## Credits and reuse

Developed with AI assistance. See [CITATION.cff](CITATION.cff) for citation metadata,
[third-party credits](THIRD_PARTY.md) and the [paper manifest](evaluation/papers/manifest.json).
No license has been selected for the original project code.
