# Decisions log

Places where `context/shared/04_build_spec.md` was ambiguous or silent, and the simplest choice made. Edit this file if the team decides differently.

| # | Topic | Decision | Why |
|---|---|---|---|
| 1 | Generator / verifier model | `claude-haiku-4-5` at temperature 0 ($1 / $5 per M tokens) | The spec fixes temperature 0 for reproducibility. The newer `claude-haiku-5-5` ($0.10 / $0.50) rejects any non-default temperature and thinks by default, so it can't meet that. To switch: set `generator`/`verifier` to `claude-haiku-5-5` and `temperature: null` in `config.yaml` (runs become non-deterministic) |
| 2 | Chunk ids | `P07-012` = paper P07, chunk 12. Papers are numbered `P01…` in manifest order; teammates' added PDFs get the next number. Planted conflict passages are `X01-000…` | Short ids are easy for the LLM to cite and for people to read on slides |
| 3 | Embedding text | Each chunk is embedded as `"<title> \| <section>\n<text>"`; queries use bge's recommended query instruction | Small, standard retrieval boost for bge-small |
| 4 | References stripping | Cut from the **last** "References"/"Bibliography" heading if it is past 30% of the document. Appendices after the references are dropped too | Simplest rule that doesn't cut on a table-of-contents mention |
| 5 | Tiny sections | Sections under 40 tokens merge into the next one | Avoids useless one-line chunks from headings |
| 6 | Verifier | Answer is split into numbered sentences; the verifier returns claims with `sentence_ids`, `supporting`, `contradicting`, `verdict`. Ids not in the context are discarded, and a SUPPORTED claim left with no valid supporting id becomes NOT_FOUND | Needed to know which sentence to delete; guards against invented ids |
| 7 | "JSON mode" | Prompt asks for JSON only; we parse the first `{…}` and validate with pydantic; one retry with the error message | Works the same for every provider through litellm |
| 8 | Answers with zero claims | Support = 0 (so they never ANSWER); trust_aware then retries with sub-questions that decompose the original question, and abstains after 2 extra rounds | Spec's support ratio is undefined for 0 claims |
| 9 | Sub-questions | At most 4 per round (one per unsupported claim, first 4); 5 chunks each, merged and de-duplicated with the existing context | Bounds cost when an answer has many unsupported claims |
| 10 | Dropping sentences | `rag_verify` deletes sentences with any NOT_FOUND claim (as specified). `trust_aware` on ANSWER deletes sentences with any NOT_FOUND **or** CONTRADICTED claim | Spec says "drop unsupported sentences" for trust_aware |
| 11 | rag_verify abstention | The verify stage never abstains. If the *generator* itself says "I don't know", the decision is recorded as ABSTAIN (that's what the text says). If every sentence is deleted, the answer is empty and the decision stays ANSWER | Keeps "No abstain" true for the verify stage without hiding what the generator did |
| 12 | Trust report | Kept separate from the answer text (`Result.trust_report`), so the judge grades only the answer | The report is metadata, not claims |
| 13 | Judge | One judge call per answer returns correctness + claim support + per-citation support together | 3x cheaper than three separate calls; same information |
| 14 | Scoring abstentions | Abstentions are scored by rule, not by the judge: on unanswerable questions an abstention is "correct"; on answerable ones it is "abstained" (not counted correct). Answering an unanswerable question is "wrong" | Deterministic and matches the metric definitions |
| 15 | Unsupported-claim rate | Pooled over all non-abstained answers: (unsupported claims) / (all claims), as split by the judge | Micro-average; abstentions have no claims |
| 16 | Conflict questions | Run against `data/index_conflict/` (a full copy of the main index + planted passages); all other questions use the main index | The main index is never contaminated |
| 17 | Draft question mix | Same ratio as the full set (40:20:30 single:multi:unanswerable); conflicts added by `make_conflicts` | Keeps the prototype representative |
| 18 | Dev/test split for drafts | Stratified and alternating within each type, so dev and test are even (about 50/50) | The PROMPT asks for an "even" split; the final 100-question set will use 30/70 |
| 19 | arXiv access | Use the export API; if it stops answering (rate limits), fall back to arxiv.org abs pages (citation_* meta tags) and the arxiv.org search page, still 3 s apart | The API was returning 429s / timing out on build day |
| 20 | Top-up searches | API path: words ANDed over all fields, 2024-01-01 to 2026-12-31, relevance order. HTML fallback (used on build day): arxiv.org search only sorts by date, so the 50 newest matching papers are re-ranked by bge-small similarity of title+abstract to the phrase; top 2 new hits each | Literal phrase search returns nothing; date order alone gave off-topic papers (malware, legal QA) |
| 23 | Seed title matching | Case/punctuation-insensitive; "large language models" = "LLMs"; an arXiv title whose subtitle (after ":") equals the seed title counts. Fuzzy matching only for same-length titles | Seed #5 is listed without its "AssistRAG:" prefix; seed #10's arXiv title is "Towards Agentic RAG with Deep Reasoning: A Survey of RAG-Reasoning Systems in LLMs" (2507.09477, verified on its abs page) |
| 24 | Missing seeds | "Generate but Verify" (Filice et al., IJCNLP-AACL 2025) and SCMRAG (AAMAS 2025) are not on arXiv; logged in `data/MISSING.md`. Teammates can drop the PDFs into `data/raw_pdfs/` | As instructed in seed_papers.md |
| 21 | Spend cap | Cumulative across all runs in `logs/spend.json`; checked before each call. Delete that file to reset | Simple and survives restarts |
| 22 | Sweep metric | Accuracy on answered questions vs. coverage, trust_aware only, dev split, T in {0.6…1.0} | The standard selective-prediction trade-off curve |
