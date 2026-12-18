# Known limitations

- No OCR. Figures and image equations are not read.
- Table, heading, title, column and margin detection are heuristics. Tables without ruled
  lines are read from word spacing; rotated, multi-level-header and cell-merged tables can fail.
  Automated table tests use generated PDFs. Some tables in the U-Net papers were checked by hand;
  rotated row labels and dotted gaps still lose rows.
- "Not answered" notices use word matching and can occasionally fire although a claim did answer.
- Authors come only from embedded PDF metadata; year only from a dated line on page 1.
- Verification cannot prove entailment. The thresholds are untuned. Hedge and negation checks
  use English word lists, so some accurate claims need the second check or stay "partial".
- Conflicts between sources are only reported if the model notices them in the retrieved
  passages. Nothing searches for contradictions independently.
- Long papers: summaries read shortened passages from each section, not the whole text.
- Cross-study ranking detection is word-based: it can miss rankings or suppress valid ones.
- The parser memory cap applies on Linux; other systems rely on the time limit.
- Quotas are in memory, per server process, and reset on restart. There is no user
  authentication, so a public deployment needs its own abuse protection.
- Only retrieval has been measured; answer quality has not. See
  [evaluation notes](../evaluation/README.md).
