<div align="center">

<img src="assets/icon.svg" width="66" alt="">

# Citeluma

**Agentic RAG Research Assistant**  
Discover. Analyze. Verify.

[![Launch Citeluma](https://img.shields.io/badge/Launch_Citeluma-2563EB?style=for-the-badge&logo=streamlit&logoColor=white)](https://citeluma.streamlit.app/)
[![CI](https://github.com/tcdev2021/agentic-rag-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/tcdev2021/agentic-rag-research-assistant/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)

Ask questions across research papers, compare methods, and trace each cited claim back to the page.

[Live demo](https://citeluma.streamlit.app/) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Quick start](#quick-start) · [Portfolio](https://tcdev.vercel.app/)

</div>

[![Citeluma workspace with PDF upload, sample papers and research tools](docs/screenshots/1-home-desktop.png)](https://citeluma.streamlit.app/)

## Try a comparison

**One study reports 94.1% accuracy. Another reports an AUC of 0.89. Which model performed better?**

I built Citeluma for the part of reading a paper that comes after finding the score. I want to see how the authors split the data, what they measured, and which passage supports their conclusion.

1. Open the [live demo](https://citeluma.streamlit.app/) and select **Try Sample Papers**.
2. Select **Teaching Study A** and **Teaching Study B**. Enable Groq if you want a generated answer.
3. Ask *Which study gives stronger evidence of generalization, and why?* Open the citations to check the split and reported metrics.

| What to check | Study A | Study B |
| --- | --- | --- |
| Model | DenseNet-121 | ResNet-50 |
| Split | By patient | By image |
| Test result | AUC of 0.89 | Accuracy of 94.1% |
| Main concern | No external validation | A patient could appear in both training and test sets |

Study A gives more confidence that the test patients were unseen during training. Whether its model performs better remains open. A fair comparison would use the same metric and test cohort.

> [!NOTE]
> The sample papers and their results are fictional. You can also upload up to five English, text-based PDFs of 10 MB each, with a combined limit of 150 pages.

## Explore the workspace

| Inspect a citation | Compare papers |
| :---: | :---: |
| [![Answer with a page citation from a synthetic table](docs/screenshots/2-cited-answer-desktop.png)](docs/screenshots/2-cited-answer-desktop.png) | [![Side-by-side paper comparison](docs/screenshots/4-compare-desktop.png)](docs/screenshots/4-compare-desktop.png) |
| Open the source passage behind a claim. | Review methods, datasets, results and limitations. |

[Discover papers](docs/screenshots/3-discover-desktop.png) · [Evaluation dashboard](docs/screenshots/5-evaluation-desktop.png) · [Mobile view](docs/screenshots/1-home-mobile.png) · [Interface notes](docs/interface.md)

## Architecture

Citeluma uses LangGraph to coordinate retrieval-augmented generation (RAG). The agent can search again when evidence is weak, answer directly from a table, or explain what it couldn’t find.

```mermaid
flowchart TD
    A[Question and selected papers] --> B[Route request]
    B --> C[Retrieve passages]
    B --> D[Propose external search]
    C --> E{Enough evidence?}
    E -->|Weak| F[Rewrite query once]
    F --> C
    E -->|No relevant passages| G[Report missing evidence]
    E -->|Yes| H[Read a table or draft an answer]
    H --> I[Check claims and citations]
    I --> J[Show answer, sources and caveats]
```

| Component | Design choice |
| --- | --- |
| [PDF extraction](src/documents/parser.py) | Keep page references with text and tables so readers can find the original passage. |
| [Routing](src/agent/routing.py) | Handle explicit requests with rules. Let the model select tools for ambiguous questions. |
| [Hybrid search](src/retrieval/index.py) | Combine BM25 keyword matches and FAISS vector results using reciprocal rank fusion. Fall back to keywords if the embedding model is unavailable. |
| [Comparison](src/agent/ranking.py) | Check metric names before drawing conclusions from two scores. |
| [Verification](src/agent/evidence.py) | Check quotations, numbers, units and qualifiers. A second model call can review paraphrases against the cited text. |

The [agent](src/agent/graph.py) has a default budget of **four model calls per request**. It can make one targeted attempt to fill missing parts of a response. A **Supported** label still warrants a look at the cited passage.

## Evaluation

**BM25 alone ranked the first relevant passage highest on average.** Adding BGE matched its recall. Query planning did not improve recall in this experiment.

| Single-query retrieval | Recall@5 ↑ | MRR ↑ |
| --- | ---: | ---: |
| BM25 | **0.9405** | **0.8659** |
| BM25 + BGE | **0.9405** | 0.8183 |
| BM25 + MiniLM | 0.9167 | 0.8063 |

The dataset contains 60 questions across 13 papers from the *Journal of Open Source Software*. The table covers the 42 answerable questions in the evaluation split. Recall@5 measures how many reference passages appear in the top five results. MRR rewards an earlier first match.

These scores measure passage retrieval only. The questions were AI-generated, lacked independent human review and were revisited during development.

[All six configurations and reproduction steps](evaluation/README.md) · [Raw results](evaluation/results) · [Known limitations](docs/limitations.md)

## Quick start

Use **Python 3.12**. Local search, comparison and exports work without API keys. The embedding model downloads on first use.

```bash
git clone https://github.com/tcdev2021/agentic-rag-research-assistant.git
cd agentic-rag-research-assistant
```

<details open>
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

</details>

<details>
<summary><strong>Linux and macOS</strong></summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Linux only. Skip this line on macOS.
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

</details>

<details>
<summary><strong>Optional services and configuration</strong></summary>

Copy [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) to `.streamlit/secrets.toml`. Uncomment the entries you need, add your values and restart the app. Keep this file out of Git.

| Setting | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Generate answers after user consent |
| `OPENALEX_API_KEY` | Use an OpenAlex key for discovery |
| `CROSSREF_MAILTO` | Provide a contact address for DOI lookups |
| `CITELUMA_REPOSITORY_URL` | Link the About page to your repository |
| `CITELUMA_KEYWORD_ONLY` | Set to `1` in the environment to skip model loading |

</details>

<details>
<summary><strong>Tests and deployment</strong></summary>

Run these commands with the virtual environment activated.

```bash
python scripts/verify.py
# Optional live checks use API quota
python scripts/verify.py --live
```

The offline command checks dependencies, Ruff, tests, synthetic verification scenarios and Streamlit startup. The live checks cover embeddings, cited answers, comparison coverage, OpenAlex and Crossref. The two Groq questions can use up to eight calls. [Verification notes](docs/ENGINEERING_AUDIT.md)

The public demo runs on Streamlit Community Cloud with Python 3.12 and `app.py` as the entry point. Configure secrets in the host dashboard. Visitors share API quotas and usage counters reset on restart. Wider deployments need persistent rate limits and access controls.

</details>

> [!IMPORTANT]
> With your consent, Groq receives the question, selected passages and limited conversation history. Discovery sends search terms or identifiers to external services. Keep confidential manuscripts, personal information and patient data out of the public demo.

---

**[Tapas Chandra Dev](https://tcdev.vercel.app/)** · [Citation](CITATION.cff) · [Third-party credits](THIRD_PARTY.md) · [Paper sources](evaluation/papers/manifest.json)

Developed with AI assistance. No license has been selected for the original code.
