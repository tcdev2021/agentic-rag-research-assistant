# Evaluation

## Real-paper retrieval results

60 questions (56 answerable, 4 unanswerable) over 13 CC BY 4.0 papers from the
Journal of Open Source Software: 4 development papers (15 questions) and 9 held-out papers
(45 questions). Held-out questions were written after the retrieval code was frozen and run
once. One parser cleanup (ignoring mostly empty "tables" drawn by figures) was made after the
held-out text had been read and before the run. After that run, external-search wording,
"the first study" detection, the relevance rule for interpretations and table reading were also
changed. Retrieval was re-run after all of these and gave the same numbers, but the held-out set
is no longer untouched.

| Held-out, 42 answerable | Recall@5 | Precision@5 | MRR | All facts found (7 multi-part) |
| --- | --- | --- | --- | --- |
| Plain BM25, one query | 0.94 | 0.22 | 0.87 | 0.86 |
| Planned BM25 (as the app retrieves) | 0.94 | 0.22 | 0.86 | 0.86 |

Planned retrieval showed **no improvement** on this set. Precision@5 is low by construction:
most questions have one reference passage. These are retrieval figures only. No answer was
generated. The papers are short software papers, and the questions were written by the AI
developer and not checked by a person.

    python -m evaluation.fetch_papers
    python -m evaluation.real_papers --split all --save
    python -m evaluation.harness --kind research --with-model \
        --questions evaluation/papers/questions_heldout.json --corpus evaluation/papers/pdfs

The last command needs a Groq key and the embedding model, spends quota, and has not been run.
Use `--limit 10` for a small first run.

## Hybrid retrieval replication

Run `python -m evaluation.hybrid --save` after downloading the papers. This evaluates the
same 42 answerable questions with BGE Small and MiniLM and saves the [results](results/hybrid_heldout.json).
Both paths combine BM25 and FAISS. Standard uses one ranked query. Planned uses the graph with
no LLM provider. Model tokenizers and maximum input lengths can change the chunks. Treat this as
a comparison of configurations, not an isolated test of encoder quality.
The keyword-only results describe separate runs without embedding models.

The scorer requires the reference filename, PDF page and a normalized passage substring.
Recall@5 averages the fraction of each question’s references found in five passages.
Precision@5 counts matching passages divided by five. MRR uses the first matching rank
in the returned list. Planned results can include more than five passages.
Latency excludes ingestion and is hardware dependent. Neither path measures generation.
See [the project overview](../README.md) for the full comparison.

## Fixture checks (not research evidence)

`fixtures/questions.json` holds 13 questions (3 unanswerable) over the three fictional PDFs, with
reference passages, pages, expected answers and expected tools. They check that the pipeline
behaves as intended on tiny, clean documents, so scores on them say nothing about real papers.

    python -m evaluation.harness                # retrieval only, no key
    python -m evaluation.harness --with-model   # adds the three answering systems

Output goes to `fixture_runs/` (ignored by git). The app's Evaluation view does not show it.

## Future evaluation with human labels

1. **Corpus.** 10 to 15 papers whose licences permit this use (for example CC BY), from at least
   three disciplines, including two-column layouts and dense tables. Record DOI, licence, version
   and file hash for each. Do not commit the PDFs unless redistribution is permitted.
2. **Questions.** About 60: 25 factual, 10 numeric or table, 10 multi-paper, 5 summary or
   critique, 10 unanswerable. A person writes and verifies each reference passage, page and
   expected answer; a second person checks at least 20%. Freeze the file before any run, and keep
   a separate development set for tuning.
3. **Systems.** The same model without retrieval, standard dense RAG, and agentic hybrid RAG,
   with identical questions, corpus, prompts where applicable, settings and budgets.
4. **Embedding baseline.** bge-small-en-v1.5 against all-MiniLM-L6-v2, both at a common
   200-token chunk size that fits MiniLM's input limit.
5. **Run.** `python -m evaluation.harness --kind research --questions q.json --corpus DIR
   --with-model`. Set `CITELUMA_EMBEDDING_REVISION` to pin the embedding model. Note that free
   provider limits may require running across several days.

## Metrics

| Metric | Source | Applies to |
| --- | --- | --- |
| Recall@5, Precision@5, MRR | reference passages | retrieval and RAG systems |
| expected_terms_match | automatic string proxy | answerable questions |
| Correctness, faithfulness | human review of the exported CSV | all answering systems |
| Automated citation support | code verifier (and agent's second check) | dense and agentic |
| Routing accuracy | expected tool label | agentic only |
| Abstention accuracy | answerable flag | all answering systems |
| Latency, model calls, tokens | measured | all |

Inapplicable and unmeasured values are `null`, never zero. Citation support for dense RAG omits
the second model check, so it is not directly comparable with the agentic figure.

## Human and judge review

For a future validation study, have two reviewers score correctness and faithfulness from 0 to 1 without seeing which system
produced an answer (shuffle the CSV and hide the first column). Report agreement and resolve
differences. `judge_ragas.py` is an optional extra opinion, reported separately, never mixed
with human scores, and spot-checked by a person.
