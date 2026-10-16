# Progress log

## Session 1: Fri Oct 16, 2026

### Done
- [x] Project scaffold: uv `pyproject.toml`, `Makefile`, `config.yaml`, `.env.example`, `.gitignore`, git repo
- [x] All prompts as plain text in `src/tarag/prompts/`
- [x] `make papers`: **18 PDFs** (10 of 12 seeds + 8 top-ups, 2024-2026); 2 seeds not on arXiv (`data/MISSING.md`)
- [x] `make ingest`: **18 papers, 363 pages, 591 chunks, 0 failures**; re-run adds 0 (incremental confirmed); spot-checked retrieval lands on the right paper/section
- [x] Demo boots (`AppTest`: no exceptions, sidebar shows 18 papers / 591 chunks)
- [x] `llm.py`: litellm wrapper; logs tokens/cost/latency per call to `logs/llm_calls.jsonl`; `$10` cap via `logs/spend.json`
- [x] `systems.py`: `direct`, `rag`, `rag_verify`, `trust_aware` with one shared `Result`
- [x] Verifier (one JSON call, pydantic, one retry) and decide rules (`decide.py`)
- [x] CLI `python -m tarag.ask` (with `--compare`, `--index conflict`)
- [x] `draft_questions`, `make_conflicts`, `eval` (judge, metrics, charts, SUMMARY.md, `--sweep`) written
- [x] Streamlit demo `app.py`
- [x] 35 pytest tests (chunking, every decide branch, verifier parsing, Result shape) passing

### Blocked / not yet run
- [ ] **Needs `ANTHROPIC_API_KEY` in `.env`:** end-to-end smoke test, `make questions`, `make conflicts`, `make eval`, `make sweep`, real demo answers
- [ ] **Recommended `OPENAI_API_KEY`:** without it the judge = the generator (loud warning printed)
- [ ] `docs/MIDTERM_STATUS.md`: must be written from real runs, so it waits for the eval
- [ ] Demo screenshots in `docs/screenshots/`

### Next
1. Add keys → `uv run python -m tarag.ask --compare "<question>"` smoke test
2. `make questions && make conflicts && make eval && make sweep`
3. Screenshots → `docs/MIDTERM_STATUS.md`
4. Copy status, SUMMARY.md, and screenshots to Drive "2 Build Status"

### Issues
- The arXiv export API returned 429s and timed out on build day; the fetcher falls back to arxiv.org HTML pages.
- Disk space on the Mac is tight (~3 GB free after torch + corpus). `uv cache clean` would free ~1.9 GB.
- arXiv's web search has no relevance sort, so top-ups are re-ranked locally by embedding similarity (see DECISIONS #20). Re-run `make papers` when the API is back if you want arXiv's own relevance ranking.
