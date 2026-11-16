# Trust-Aware Adaptive RAG (prototype)

CAP 5602 · Group 8 "Trust Issues" · FIU Fall 2026

A question-answering system over research papers on LLM reliability that checks every claim in its draft answer against the retrieved passages, then **answers**, **retrieves more**, **flags a conflict**, or **abstains**. It is compared against three baselines in one codebase:

| System | Steps |
|---|---|
| `direct` | LLM only, no retrieval |
| `rag` | top-5 retrieval → generate with `[chunk_id]` citations (may say "I don't know") |
| `rag_verify` | `rag` → verify claims → delete unsupported sentences |
| `trust_aware` | retrieve → generate → verify → decide, up to 2 retrieve-more rounds |

The design follows `../context/shared/04_build_spec.md`; choices the spec left open are in [`DECISIONS.md`](DECISIONS.md).

## Setup in 5 steps

1. Install [uv](https://docs.astral.sh/uv/) (`brew install uv`), then run `make setup` (creates `.venv` and `.env`).
2. Put your `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` in `.env`. The Gemini key makes a Gemini model the judge (`config.yaml` → `models.judge`), a different model family from the Claude generator, so the system doesn't grade itself. Without it the judge falls back to Claude with a loud warning.
3. `make papers` downloads about 20 seed PDFs from arXiv into `data/raw_pdfs/` (3 s between calls).
4. `make ingest` parses, chunks, and embeds them into `data/index/` (the first run downloads bge-small, about 130 MB).
5. `make demo` opens the Streamlit demo at http://localhost:8501. Three one-click demo buttons load the presentation examples (verified answer, planted conflict, missing evidence); the sidebar toggle **Replay saved runs** shows the recorded runs from `demo_outputs/` with no API calls. Presenter scripts: `docs/demo_script.md`, `docs/script_ibraheem_slides_4-8.md`. Or ask from the terminal:
   ```bash
   uv run python -m tarag.ask --system trust_aware "How does Self-RAG decide when to retrieve?"
   uv run python -m tarag.ask --compare "..."
   ```

## Adding papers (teammates)
Drop PDFs into `data/raw_pdfs/` and run `make ingest` again. New files get the next paper id (`P21`, `P22`, …) and are added without re-embedding the papers already indexed. Fill in their `authors`/`year`/`subtopic` in `data/corpus_manifest.csv` afterwards.

## Questions, conflicts, evaluation

```bash
make questions     # python -m tarag.draft_questions --n 30 -> data/qa/draft.jsonl + draft_for_review.csv
make conflicts     # python -m tarag.make_conflicts --n 5   -> data/index_conflict/ + conflict questions
make eval          # all 4 systems x all questions          -> results/<timestamp>/ and results/latest/
make sweep         # T_answer in {0.6..1.0} on dev           -> results/latest/sweep_accuracy_vs_coverage.png
make test          # pytest
```

Reviewers: open `data/qa/draft_for_review.csv` in Google Sheets and fill in the `decision (keep/fix/reject)`, `fixed_*`, and `verified_by` columns.

`results/latest/SUMMARY.md` is the plain-English results page. **Numbers from LLM-drafted, unverified questions are preliminary.**

## Where things are

| Path | What |
|---|---|
| `config.yaml` | Models, `T_answer`, max rounds, top-k, chunk size, `$10` spend cap |
| `src/tarag/prompts/*.txt` | Every prompt, as plain text (quote these in the paper) |
| `src/tarag/systems.py` | The 4 systems and the `Result` they return |
| `src/tarag/decide.py` | The decision rules |
| `src/tarag/verify.py` | Claim verifier (one JSON call per answer) |
| `src/tarag/eval.py` | Judge, metrics, charts, `SUMMARY.md` |
| `logs/llm_calls.jsonl`, `logs/spend.json` | Every LLM call with tokens, cost, latency; running total |
| `docs/MIDTERM_STATUS.md` | Status page for the slides team |
| `PROGRESS.md` | Done / next / issues, for the next work session |
