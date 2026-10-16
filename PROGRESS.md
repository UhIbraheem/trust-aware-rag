# Progress log

## Session 1: Fri Oct 16, 2026

### Done
- [x] Project scaffold: uv `pyproject.toml`, `Makefile`, `config.yaml`, `.env.example`, `.gitignore`, git repo
- [x] All prompts as plain text in `src/tarag/prompts/`
- [x] `make papers`: arXiv fetcher (title-checked, 3 s spacing, HTML fallback when the export API rate-limits)
- [x] `make ingest`: pymupdf4llm → strip References → section chunks (500/80 tokens) → bge-small → Chroma; incremental
- [x] `llm.py`: litellm wrapper; logs tokens/cost/latency per call to `logs/llm_calls.jsonl`; `$10` cap via `logs/spend.json`
- [x] `systems.py`: `direct`, `rag`, `rag_verify`, `trust_aware` with one shared `Result`
- [x] Verifier (one JSON call, pydantic, one retry) and decide rules (`decide.py`)
- [x] CLI `python -m tarag.ask` (with `--compare`, `--index conflict`)
- [x] `draft_questions`, `make_conflicts`, `eval` (judge, metrics, charts, SUMMARY.md, `--sweep`) written
- [x] Streamlit demo `app.py`
- [x] 32 pytest tests (chunking, every decide branch, verifier parsing, Result shape) passing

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
- Disk space on the Mac is tight (~4 GB free after installing torch).
