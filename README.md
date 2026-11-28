# Trust-Aware RAG

Group 8 ("Trust Issues") project for CAP 5602, Intro to AI, at FIU, Fall 2026.

It's a question-answering app over about 20 research papers on LLM reliability. Normal RAG pulls some passages and lets the model answer. Ours checks every sentence of the draft answer against those passages first, then decides what to do:

- **Answer** if the claims are backed up
- **Retrieve more** if they aren't (up to 2 extra rounds)
- **Flag a conflict** if two sources disagree
- **Abstain** if the evidence just isn't there

We compare it against three simpler setups in the same codebase:

| System | What it does |
|---|---|
| `direct` | Just the LLM, no retrieval |
| `rag` | Top 5 passages, answer with citations |
| `rag_verify` | `rag`, then delete any sentence the verifier can't support |
| `trust_aware` | Ours: retrieve, answer, verify, decide |

The search index is already built and checked in (`data/index/` and `data/index_conflict/`), so you don't need the PDFs to run the demo.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) (`brew install uv` on Mac) and an Anthropic API key.

```bash
git clone https://github.com/UhIbraheem/trust-aware-rag.git
cd trust-aware-rag
make setup          # installs everything and creates .env
```

Open `.env` and paste your `ANTHROPIC_API_KEY`. Then:

```bash
make demo           # opens http://localhost:8501
```

The first question takes a bit longer because it downloads the embedding model (bge-small, about 130 MB).

No API key? Turn on **Replay saved runs** in the sidebar. It plays back the runs saved in `demo_outputs/` without calling any API.

## Hosting it (Streamlit Community Cloud)

1. Fork this repo, or ask to be added as a collaborator.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick the repo, branch `master`, and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and add this to Secrets:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
4. Deploy. It installs from `uv.lock` (CPU-only torch on Linux, so the build stays small). The first build takes a few minutes.

Heads up: anyone with the link can spend money on whoever's key is in Secrets. Keep the link inside the group, or set a spending limit on that key in the Anthropic console. The `$10` cap in `config.yaml` is tracked in `logs/spend.json`, which gets wiped whenever the hosted app restarts, so don't count on it there.

## Other commands

```bash
make test        # unit tests
make eval        # run all 4 systems on all questions, results go to results/latest/
make sweep       # try different answer thresholds on the dev split
make papers      # re-download the PDFs from arXiv (only needed to rebuild the index)
make ingest      # rebuild the index from data/raw_pdfs/
```

`make eval` also needs a `GEMINI_API_KEY`. We use Gemini as the judge so Claude isn't grading its own answers. Without it, the judge falls back to Claude and prints a warning.

To add papers, drop the PDFs in `data/raw_pdfs/` and run `make ingest`. Only new files get embedded. Then fill in their author, year, and subtopic in `data/corpus_manifest.csv`.

You can also ask from the terminal:

```bash
uv run python -m tarag.ask --system trust_aware "How does Self-RAG decide when to retrieve?"
uv run python -m tarag.ask --compare "How does Self-RAG decide when to retrieve?"
```

## Where things are

| Path | What's there |
|---|---|
| `app.py` | The Streamlit demo |
| `config.yaml` | Models, answer threshold, top-k, chunk size, spend cap |
| `src/tarag/systems.py` | The 4 systems |
| `src/tarag/verify.py` | The claim checker |
| `src/tarag/decide.py` | The answer / retrieve more / conflict / abstain rules |
| `src/tarag/prompts/` | Every prompt as a plain text file |
| `src/tarag/eval.py` | Judge, metrics, charts |
| `results/latest/SUMMARY.md` | Results in plain English |
| `data/qa/` | Test questions and the planted conflicts |
| `DECISIONS.md` | Design choices and why we made them |
| `docs/` | Demo and presentation scripts |

The test questions were drafted by an LLM and only partly reviewed by us, so treat the numbers in `results/` as preliminary.
