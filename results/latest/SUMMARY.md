# Preliminary results

_Run: 20261017-124131 · questions: `/Users/uh_ibraheem/Downloads/CAP5602_TrustIssues/trust-aware-rag/data/qa/draft.jsonl` (split: all) · generator/verifier: `claude-haiku-4-5` · judge: `gemini/gemini-3.8-flash` · T_answer = 0.8_

> **These are preliminary numbers.** The questions were drafted by an LLM and have **not yet been checked by a person**, the set is small, and each number can swing a lot with a few questions. Use them to show the pipeline works, not as findings.

> **Warning: 56 answers were not scored by the judge** (see `judge_error` in per_question.jsonl). Accuracy, unsupported-claim rate, and citation precision are incomplete. Re-score with `python -m tarag.eval --rejudge <this results folder>`.

**Corpus:** 18 papers, 591 chunks. **Questions:** 35 (5 conflict, 7 multi, 13 single, 10 unanswerable).

## Main table

| System | Accuracy | Unsupported-claim rate | Citation precision | Abstention recall | Abstention precision | Coverage | Conflict flag rate | $/question | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|
| Direct LLM | 0% | 100% | n/a | 80% | 30% | 24% | 0% | $0.0003 | 0.6s / 1.9s |
| Conventional RAG | 8% | 12% | 100% | 90% | 53% | 68% | 0% | $0.0027 | 2.1s / 4.5s |
| RAG + Verification | 4% | 18% | 100% | 90% | 53% | 68% | 0% | $0.0051 | 2.9s / 11.6s |
| Trust-Aware RAG | 4% | 18% | 100% | 90% | 64% | 80% | 40% | $0.0114 | 8.2s / 17.7s |

## What the columns mean (plain English)

- **Accuracy**: of the questions that *do* have an answer in the papers, the share the judge marked fully correct. Saying "I don't know" counts as not correct.
- **Unsupported-claim rate** (our hallucination measure): split every answer into small factual claims; this is the share of claims that nothing in the papers backs up. **Lower is better.**
- **Citation precision**: when an answer cites a passage, how often that passage really says what the sentence claims.
- **Abstention recall**: of the questions the papers *can't* answer, how often the system correctly said it didn't know.
- **Abstention precision**: of all the times the system said "I don't know", how often that was the right call.
- **Coverage**: of the answerable questions, how often the system gave an answer at all (instead of abstaining). Always read it next to accuracy: a system that abstains on everything is never wrong but useless.
- **Conflict flag rate**: of the planted-conflict questions, how often the system noticed the contradicting passage.
- **$/question, latency**: the price of the extra checking (generation-side only; judge cost excluded).

## Plain-English readout (generated from the table above)

- **H1 (fewer unsupported claims):** Trust-Aware RAG's unsupported-claim rate was 18%, higher than Conventional RAG's 12%.
- **H2 (better abstention without losing coverage):** on unanswerable questions Trust-Aware RAG abstained 90% of the time vs. 90% for Conventional RAG; on answerable questions its coverage was 80% vs. 68%.
- **H3 (bounded cost):** Trust-Aware RAG cost $0.0114 per question vs. $0.0027 (4.3x) and took a median 8.2s vs. 2.1s.
- With this few questions, differences of a few points are within noise.

## By question type

| Type | System | n | Correct | Abstained | Flagged conflict |
|---|---|---|---|---|---|
| conflict | Direct LLM | 5 | 0% | 80% | 0% |
| conflict | Conventional RAG | 5 | 0% | 20% | 0% |
| conflict | RAG + Verification | 5 | 0% | 20% | 0% |
| conflict | Trust-Aware RAG | 5 | 0% | 20% | 40% |
| multi | Direct LLM | 7 | 0% | 71% | 0% |
| multi | Conventional RAG | 7 | 0% | 71% | 0% |
| multi | RAG + Verification | 7 | 0% | 71% | 0% |
| multi | Trust-Aware RAG | 7 | 0% | 43% | 0% |
| single | Direct LLM | 13 | 0% | 77% | 0% |
| single | Conventional RAG | 13 | 15% | 15% | 0% |
| single | RAG + Verification | 13 | 8% | 15% | 0% |
| single | Trust-Aware RAG | 13 | 8% | 8% | 0% |
| unanswerable | Direct LLM | 10 | 80% | 80% | 0% |
| unanswerable | Conventional RAG | 10 | 90% | 90% | 0% |
| unanswerable | RAG + Verification | 10 | 90% | 90% | 0% |
| unanswerable | Trust-Aware RAG | 10 | 90% | 90% | 0% |

## Charts

![Metrics by system](metrics_by_system.png)

![Cost vs unsupported-claim rate](cost_vs_unsupported.png)

_Errors (excluded from metrics): 0. Total generation spend this run: $0.68; judge spend: $0.06._
