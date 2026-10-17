.PHONY: setup papers ingest demo eval sweep test questions conflicts status regrade

setup:
	uv sync
	@test -f .env || cp .env.example .env
	@echo "Now put your ANTHROPIC_API_KEY (and optionally OPENAI_API_KEY) in .env"

papers:
	uv run python -m tarag.fetch_papers

ingest:
	uv run python -m tarag.ingest

questions:
	uv run python -m tarag.draft_questions --n 30

conflicts:
	uv run python -m tarag.make_conflicts --n 5

demo:
	uv run streamlit run app.py

eval:
	uv run python -m tarag.eval --systems all --qa data/qa/draft.jsonl --split all

sweep:
	uv run python -m tarag.eval --sweep --qa data/qa/draft.jsonl

test:
	uv run pytest -q

status:
	uv run python -m tarag.status

# Re-score the saved main run and sweep with the judge (no re-generation), then rebuild the status page.
regrade:
	uv run python -m tarag.eval --rejudge results/20261017-124131
	uv run python -m tarag.eval --rejudge results/20261017-124603-sweep
	uv run python -m tarag.status
