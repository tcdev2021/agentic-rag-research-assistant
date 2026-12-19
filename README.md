#Citeluma

Agentic RAG Research Assistant · Discover. Analyze. Verify.

Try Citeluma live · GitHub Actions

One paper reports 94.1% accuracy. Another reports an AUC of 0.89. Which model performed better?

Those two numbers alone can’t tell us. I built Citeluma to make it easier to check what each
paper measured, how the authors split their data, and where they reported the result.
You can try this comparison with the two fictional pneumonia studies included in the app.

Tapas Chandra Dev · Evaluation · Interface · Limitations · Third-party credits



View a cited answer from a synthetic PDF · Mobile layout

Try it locally

Use Python 3.12. On Windows, run these commands in PowerShell from the repository root.

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run app.py

On Linux or macOS, use the following commands. Skip the CPU wheel command on macOS.

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py

Choose Try Sample Papers. Search for What was the test AUC of the DenseNet-121?
Open the passage from Teaching Study A, page 2, and check the reported value of 0.89.

For a comparison, select studies A and B. Look at the data splits. Study A keeps each
patient in a single group. Study B splits by image, so the same patient could appear in
training and testing. That risk matters even before you compare the metrics.

Use Reset session before switching to your own PDFs. The default workspace holds
five English text PDFs, up to 10 MB each and 150 pages combined.

Optional services

Without a key, start with evidence search, paper comparison and exports. BGE downloads on
first use. If it is unavailable, the app falls back to keyword retrieval. To use generated
answers, copy .streamlit/secrets.toml.example to
.streamlit/secrets.toml, uncomment the relevant entries, enter your own values and restart.
The same names work as environment variables.

Setting

Purpose

GROQ_API_KEY

Enables generation after consent

OPENALEX_API_KEY

Academic search allowance

CROSSREF_MAILTO

Contact for DOI lookups

CITELUMA_REPOSITORY_URL

Optional About link

CITELUMA_KEYWORD_ONLY

Set to 1 to skip model loading

Never commit secrets. With consent, selected text, questions and limited history go to Groq.
Discovery requests send search terms or identifiers to external services. Avoid sensitive
documents, patient data and unpublished manuscripts. The application has no user accounts.

How a question moves through the code

Step

What happens

Start here

Read

Extract text and tables from the PDF and keep each passage’s page number.

PDF parser

Route

Use rules for clear requests and let the model select tools for ambiguous ones.

Routing

Search

Search each part of the question separately. Combine keyword and vector rankings using reciprocal rank fusion.

Retrieval

Compare

Check whether the two reported scores refer to different metrics before attempting a ranking.

Metric checks

Verify

Check citations, numbers, units and wording against the retrieved passages. Send paraphrases that need review to a second model call when available.

Evidence checks

ResearchAgent coordinates these steps with LangGraph. It can rewrite a
weak search once and make one targeted attempt to fill missing parts of an answer. Each
request has a budget of four model calls. Open the cited passage to check any claim marked
Supported, especially when a conclusion depends on a condition or a caveat.

Retrieval results

The evaluation set contains 60 questions about 13 software papers. The table covers the
42 answerable questions in the evaluation split. Recall@5 measures the share of reference
passages found in the first five results. MRR rewards finding the first match earlier.

Search

Recall@5

MRR

BM25

0.9405

0.8659

BM25 + BGE

0.9405

0.8183

BM25 + MiniLM

0.9167

0.8063

BM25 alone ranked the first match highest on average. Adding BGE tied its recall.
Splitting questions into planned searches did not improve recall in this experiment.

These figures measure retrieval only. The questions were AI-generated, lacked independent
human review and were revisited during development. See the full results and reproduction
steps for all six configurations, including failures.

Verification and deployment

Run python scripts/verify.py in the active environment for dependency checks, lint,
offline tests and Streamlit startup. Use python scripts/verify.py --live to opt into
external checks and model loading. Review skipped tests, especially when a key is missing.
The live run can consume API quota, including up to eight Groq calls across two questions.

The verification notes describe the offline tests, the
synthetic cases and the separate Windows run against live services.

The public demo runs on Streamlit Community Cloud with
Python 3.12 and app.py as the entry point. The hosted app loaded all three sample PDFs
and returned the expected AUC of 0.89 for Teaching Study A.

For your own deployment, configure secrets in the Streamlit dashboard. Visitors share
the API quota. Usage counters reset when the server restarts, so wider deployments
need persistent rate limits and access controls.

Credits and reuse

Developed with AI assistance. See CITATION.cff for citation metadata,
third-party credits and the paper manifest.
No license has been selected for the original project code.
