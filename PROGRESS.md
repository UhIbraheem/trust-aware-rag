# Progress log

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

### Blocked
- [ ] **Judge quota.** The judge is now Gemini (`gemini/gemini-3.8-flash`, DECISIONS #25), but the key's project is on the Gemini API **free tier: 20 requests/day/model**. 9 answers are judged; 56 in the main run + the whole sweep are not. **Fix: enable billing** for the key's project in Google AI Studio (est. $1–2 for this eval), then `make regrade`. Don't quote numbers from `results/latest/` until then.

### Next (once billing is on; ~150 judge calls, no re-generation)
1. `make regrade` (re-scores the main run and the sweep, then writes `docs/MIDTERM_STATUS.md`)
2. Take demo screenshots into `docs/screenshots/`, then `make status` again
3. Copy `docs/MIDTERM_STATUS.md`, `results/latest/SUMMARY.md`, screenshots to Drive "2 Build Status" (ask Ibraheem first)

### Issues / findings so far (real, not tuned away)
- Planted conflicts: the edited passage reaches the top-5 for only 3 of 5 questions, and the original + edited passage are both retrieved for only 2. In the one checked by hand (K002, test split), the verifier saw both but did not mark the contradiction. The verifier prompt was not changed, to avoid tuning on test questions.
- 2 of 140 eval runs hit a transient provider `JSONDecodeError`; `llm.complete` now retries it, and `--rejudge` re-ran both (0 errors now).
- The arXiv export API rate-limited and then stopped answering; the fetcher falls back to arxiv.org pages and ranks top-ups by embedding similarity (DECISIONS #19–20).
- Disk space is tight (~3 GB free). `uv cache clean` would free ~1.9 GB.
