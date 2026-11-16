# Progress log

## Status: prototype COMPLETE (Nov 16, 2026, final presentation)

- [x] All four systems, verifier, decision loop, retrieve-more, conflict flag and abstention working end to end
- [x] Evaluation done and judged (`results/latest/`); numbers used in the final slides
- [x] Demo polished: glass "Aurora" theme (background borrowed from Flipdeck, `static/aurora.webp`), one-click demo
      questions, side-by-side Conventional vs Trust-Aware (runs in parallel), per-round pipeline chips, conflict
      panel showing the planted vs real sentence, readable claim table
- [x] Offline safety net: "Replay saved runs" toggle + automatic fallback to `demo_outputs/*.json` if a live call fails
- [x] All three demo questions re-run live on Nov 16: ANSWER (7/7 supported), FLAG CONFLICT (vs Conventional ANSWER), ABSTAIN after 3 rounds
- [x] Presenter scripts: `docs/script_ibraheem_slides_4-8.md`, `docs/demo_script.md`
- Live demo needs only `ANTHROPIC_API_KEY`. Gemini is only the `make eval` judge; if its billing lapses, set
  `models.judge: claude-sonnet-4-5` (or any non-Haiku model) in `config.yaml` before re-running eval.
- Remaining course item: final paper (ACM, 8–12 pages), due Nov 30 11:59 AM.


## Session 1: Fri Oct 16 – Sat Oct 17, 2026

### Done
- [x] Project scaffold: uv `pyproject.toml`, `Makefile`, `config.yaml`, `.env.example`, `.gitignore`, git repo
- [x] All prompts as plain text in `src/tarag/prompts/`
- [x] `make papers`: **18 PDFs** (10 of 12 seeds + 8 top-ups, 2024-2026); 2 seeds not on arXiv (`data/MISSING.md`)
- [x] `make ingest`: **18 papers, 363 pages, 591 chunks, 0 failures**; re-run adds 0 (incremental confirmed)
- [x] `llm.py`: litellm wrapper; per-call tokens/cost/latency in `logs/llm_calls.jsonl`; `$10` cap via `logs/spend.json`
- [x] 4 systems run end to end on `claude-haiku-4-5` at temperature 0 (see DECISIONS #1 for why not Haiku 5.5)
- [x] Verifier, decide rules, retrieve-more loop, conflict flag, abstention all exercised on real questions
- [x] CLI `python -m tarag.ask` (`--compare`, `--index conflict`)
- [x] `make questions`: 30 drafted (13 single, 7 multi, 10 unanswerable), deduped, no leaked chunk ids, even dev/test split
- [x] `make conflicts`: 5 planted passages (X01–X05) in `data/index_conflict/` (596 chunks)
- [x] Full eval generation: 35 questions × 4 systems (138/140 runs OK) → `results/20261017-124131/`
- [x] Sweep generation: 19 dev questions × 5 thresholds (95/95 OK) → `results/20261017-124603-sweep/`
- [x] Eval has a judge preflight, `--no-judge`, and `--rejudge <dir>`
- [x] Streamlit demo boots; 38 pytest tests pass
- Spend so far: **$2.05** of the $10 cap

### Results (preliminary; 35 LLM-drafted, unchecked questions; judge gemini/gemini-3.8-flash)
- All 140 main-run answers and 95 sweep answers judged (0 judge errors, 0 run errors) → `results/latest/`
- Trust-Aware vs. Conventional RAG: unsupported claims 10% vs. 7% (H1 not supported yet), coverage 80% vs. 68%,
  abstention recall 90% vs. 90%, conflicts flagged 40% vs. 0%, cost 4.3x ($0.0114 vs. $0.0027/question)
- T_answer sweep: 5 thresholds collapse to 2 outcomes on 14 answerable dev questions; too small to tune
- `docs/MIDTERM_STATUS.md` generated from these files
- Spend: Claude ~$3.1 of the $10 cap (+ Gemini judge billed separately on Google, ~$0.3)

### Next
1. Ibraheem takes demo screenshots into `docs/screenshots/` → `make status`
2. Copy `docs/MIDTERM_STATUS.md`, `results/latest/SUMMARY.md`, screenshots to Drive "2 Build Status" (after Ibraheem OKs)
3. P2: ingest the team's 40 papers, re-draft ~100 questions, human review, then the real 30 dev / 70 test eval

### Issues / findings so far (real, not tuned away)
- Planted conflicts: the edited passage reaches the top-5 for only 3 of 5 questions, and the original + edited passage are both retrieved for only 2. In the one checked by hand (K002, test split), the verifier saw both but did not mark the contradiction. The verifier prompt was not changed, to avoid tuning on test questions.
- 2 of 140 eval runs hit a transient provider `JSONDecodeError`; `llm.complete` now retries it, and `--rejudge` re-ran both (0 errors now).
- The arXiv export API rate-limited and then stopped answering; the fetcher falls back to arxiv.org pages and ranks top-ups by embedding similarity (DECISIONS #19–20).
- Disk space is tight (~3 GB free). `uv cache clean` would free ~1.9 GB.
