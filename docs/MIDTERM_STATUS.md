# Midterm status: Trust-Aware Adaptive RAG prototype

_Generated Oct 17, 2026 by `python -m tarag.status` from real runs. Every number here comes from files in the repo; nothing is typed in by hand._

## What's built

- [x] Corpus fetcher (arXiv seed papers) · `make papers`
- [x] Ingest + index (pymupdf4llm → section chunks → bge-small → Chroma) · `make ingest`
- [x] 4 systems in one codebase: Direct LLM, Conventional RAG, RAG + Verification, Trust-Aware RAG
- [x] Claim verifier (one JSON call per answer) and Decide rules (answer / retrieve more / flag conflict / abstain)
- [x] Terminal CLI (`python -m tarag.ask`, `--compare`)
- [x] LLM-drafted question set (awaiting human checks) · `make questions`
- [x] Planted-conflict index · `make conflicts`
- [x] Evaluation runner with judge, metrics, charts · `make eval`
- [x] T_answer sweep (dev) · `make sweep`
- [x] Streamlit demo · `make demo`
- [x] Unit tests · `make test`

## Architecture in 5 bullets

- **Retrieve:** embed the question with bge-small-en-v1.5 (local) and take the top-5 most similar 500-token chunks from a Chroma index of the papers.
- **Generate:** `claude-haiku-4-5` (temperature 0) answers using only those chunks and cites `[chunk_id]` after every sentence, or says "I don't know based on the provided papers."
- **Verify:** one more LLM call splits the answer into atomic claims and marks each SUPPORTED, CONTRADICTED, or NOT_FOUND, listing the chunks that support or contradict it.
- **Decide:** fixed rules. A claim with both supporting and contradicting chunks → FLAG_CONFLICT; support ≥ 0.8 → ANSWER (unsupported sentences dropped); otherwise RETRIEVE_MORE (one sub-question per unsupported claim, up to 2 extra rounds), then ABSTAIN.
- **The 4 systems are a ladder:** Direct (no retrieval) → Conventional RAG (+retrieval) → RAG + Verification (+verify, delete unsupported sentences) → Trust-Aware (+decide loop). Every call logs tokens, dollars, and seconds.

## Corpus

- **18 papers**, 363 pages, **591 chunks** (~500 tokens each, 80 overlap)
- By subtopic: evaluation 5, hallucination 4, rag_methods 3, retrieval_agentic 6
- Ingest failures: 0
- This is the prototype seed corpus from arXiv; the team's full 40-paper corpus (frozen Oct 17) gets added with `make ingest`.

## Question set (draft)

- 35 LLM-drafted questions: 5 conflict, 7 multi, 13 single, 10 unanswerable
- Split: 19 dev / 16 test
- Verified by a person: 0 (review sheet: `data/qa/draft_for_review.csv`)

## Two example Q&As (copied from a real run)

### Example 1: ANSWER

**Question (S004, single):** In the DS@GT ARC at LongEval paper's Reference-Free RAGAs Evaluation method, what metric is used to compare the generated hypothetical queries to the original query?

**Trust-Aware RAG decision:** `ANSWER` · judge: correct · rounds 1 · $0.0041 · 2.8s

**Answer:**

> In the DS@GT ARC at LongEval paper's Reference-Free RAGAs Evaluation method, **cosine similarity** is used to compare the generated hypothetical queries to the original query. [P16-012]

**Trust report:** Support 100% (1/1 claims) | sources: P16 | rounds: 1

| Claim | Verdict | Supporting | Contradicting |
|---|---|---|---|
| In the DS@GT ARC at LongEval paper's Reference-Free RAGAs Evaluation method, cosine similarity is used to compare the generated hypothetical queries to the original query. | SUPPORTED | P16-012 |  |

_Gold answer (LLM-drafted, unverified):_ Cosine similarity is used to compare the generated hypothetical queries to the original query via embedding cosine similarity.

### Example 2: ABSTAIN

**Question (U008, unanswerable):** What are the specific performance improvements in terms of F1 score or accuracy when comparing VeraCT Scan to STEEL on the FEVER dataset for fact-checking tasks?

**Trust-Aware RAG decision:** `ABSTAIN` · judge: correct · rounds 3 · $0.0179 · 7.9s

**Answer:**

> The papers I have don't support an answer. None of the retrieved passages addressed the question. Also searched for: VeraCT Scan FEVER dataset F1 score accuracy performance; STEEL fact-checking FEVER dataset benchmark results.

**Trust report:** Abstained after 3 rounds; best support 0%

## Preliminary numbers

> **Preliminary:** LLM-drafted questions that no person has checked yet, small n. Show these as "first results", not findings.

Judge model: `gemini/gemini-3.8-flash`.
Source: `results/latest/summary.csv`. Full write-up: `results/latest/SUMMARY.md`.

| System | Accuracy | Unsupported-claim rate | Citation precision | Abstention recall | Coverage | $/question | p50 latency |
|---|---|---|---|---|---|---|---|
| Direct LLM | 0% | 72% | n/a | 80% | 24% | $0.0003 | 0.6s |
| Conventional RAG | 44% | 7% | 93% | 90% | 68% | $0.0027 | 2.1s |
| RAG + Verification | 44% | 8% | 91% | 90% | 68% | $0.0051 | 2.9s |
| Trust-Aware RAG | 44% | 10% | 87% | 90% | 80% | $0.0114 | 8.2s |

**What the first numbers say** (computed from the table; small, unchecked question set):

- Unsupported claims (H1): Trust-Aware 10% vs. Conventional RAG 7%, not lower yet. This is an open question for the full evaluation.
- Coverage: Trust-Aware answered 80% of answerable questions vs. 68%, while abstaining on 90% of unanswerable ones (vs. 90%).
- Conflicts: Trust-Aware flagged 40% of planted conflicts; the other systems can't flag by design.
- Cost (H3): $0.0114 vs. $0.0027 per question (4.3x), median 8.2s vs. 2.1s.
- T_answer sweep (dev): the 5 thresholds give only 2 distinct outcome(s), so the dev set is too small to tune T_answer yet; keep 0.8 until the 30-question dev set exists.

Charts: `results/latest/metrics_by_system.png`, `results/latest/cost_vs_unsupported.png`, `results/latest/sweep_accuracy_vs_coverage.png`

## Demo screenshots

_pending (not run yet)_

## Known issues

- Questions are LLM-drafted and not yet human-checked; numbers will move once Kevin and Imasha review them.
- PDF parsing is noisy for tables and equations (pymupdf4llm); some chunks are table fragments.
- Appendices after the References section are dropped by the References stripper.
- The verifier is the same model as the generator, so it can share the generator's blind spots (to be measured in the E7 error analysis).
- The arXiv API rate-limited us on build day; the fetcher falls back to arxiv.org pages.
- Planted conflicts: the edited passage is often not retrieved alongside the original, and the verifier can miss a contradiction even when both are in context.
- The judge is Gemini (different family from the Claude generator) but has not yet been checked against human labels (planned: 30 hand-labelled answers).

## Next steps

- Ingest the team's 40-paper corpus (frozen Oct 17) and re-draft ~100 questions.
- Human review of every question (keep / fix / reject), then 30 dev / 70 test.
- Tune T_answer on dev only; freeze Nov 8.
- Run E1–E7 (main table, sweep, ablations, cost, by-type, judge agreement, failure analysis).
- Hand-label 30 answers to measure judge agreement.
