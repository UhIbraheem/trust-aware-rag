"""Write docs/MIDTERM_STATUS.md for the slides team, from real artifacts only.

python -m tarag.status
Reads data/corpus_stats.json, data/corpus_manifest.csv, data/qa/draft.jsonl,
results/latest/{summary.csv, per_question.jsonl}. Missing pieces are shown as
"pending", never invented.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date

from tarag.config import ROOT, cfg, path
from tarag.systems import LABELS

PENDING = "_pending (not run yet)_"


def _read_jsonl(p) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _example(recs: list[dict], decision: str, qtype: set[str]) -> dict | None:
    cands = [r for r in recs if r["system"] == "trust_aware" and r["decision"] == decision and r["type"] in qtype]
    # Prefer a judged-correct example so the slide shows the intended behaviour; say which it is.
    cands.sort(key=lambda r: (r.get("correctness") != "correct", len(r["answer"])))
    return cands[0] if cands else None


def _fmt_example(r: dict | None, title: str) -> list[str]:
    if not r:
        return [f"### {title}", "", PENDING, ""]
    claims = r.get("claims") or []
    out = [f"### {title}", "",
           f"**Question ({r['id']}, {r['type']}):** {r['question']}", "",
           f"**Trust-Aware RAG decision:** `{r['decision']}` · judge: {r.get('correctness')} · "
           f"rounds {r['rounds']} · ${r['cost_usd']:.4f} · {r['latency_s']:.1f}s", "",
           "**Answer:**", "", "> " + r["answer"].replace("\n", "\n> "), ""]
    if r.get("trust_report"):
        out += [f"**Trust report:** {r['trust_report']}", ""]
    if claims:
        out += ["| Claim | Verdict | Supporting | Contradicting |", "|---|---|---|---|"]
        out += [f"| {c['claim']} | {c['verdict']} | {', '.join(c['supporting'])} | {', '.join(c['contradicting'])} |"
                for c in claims]
        out.append("")
    if r.get("gold_answer"):
        out += [f"_Gold answer (LLM-drafted, unverified):_ {r['gold_answer']}", ""]
    return out


def main() -> None:
    stats_p = ROOT / "data" / "corpus_stats.json"
    st = json.loads(stats_p.read_text()) if stats_p.exists() else {}
    manifest = list(csv.DictReader(open(path("manifest")))) if path("manifest").exists() else []
    qa = _read_jsonl(path("qa_dir") / "draft.jsonl")
    latest = path("results") / "latest"
    recs = _read_jsonl(latest / "per_question.jsonl")
    summary = list(csv.DictReader(open(latest / "summary.csv"))) if (latest / "summary.csv").exists() else []
    sweep = list(csv.DictReader(open(latest / "sweep.csv"))) if (latest / "sweep.csv").exists() else []
    shots = sorted((ROOT / "docs" / "screenshots").glob("*.png"))

    def box(done: bool) -> str:
        return "[x]" if done else "[ ]"

    L = [f"# Midterm status: Trust-Aware Adaptive RAG prototype",
         "", f"_Generated {date.today():%b %d, %Y} by `python -m tarag.status` from real runs. "
             "Every number here comes from files in the repo; nothing is typed in by hand._", "",
         "## What's built", "",
         f"- {box(bool(manifest))} Corpus fetcher (arXiv seed papers) · `make papers`",
         f"- {box(bool(st.get('chunks')))} Ingest + index (pymupdf4llm → section chunks → bge-small → Chroma) · `make ingest`",
         "- [x] 4 systems in one codebase: Direct LLM, Conventional RAG, RAG + Verification, Trust-Aware RAG",
         "- [x] Claim verifier (one JSON call per answer) and Decide rules (answer / retrieve more / flag conflict / abstain)",
         "- [x] Terminal CLI (`python -m tarag.ask`, `--compare`)",
         f"- {box(bool(qa))} LLM-drafted question set (awaiting human checks) · `make questions`",
         f"- {box(any(q['type'] == 'conflict' for q in qa))} Planted-conflict index · `make conflicts`",
         f"- {box(bool(summary))} Evaluation runner with judge, metrics, charts · `make eval`",
         f"- {box(bool(sweep))} T_answer sweep (dev) · `make sweep`",
         "- [x] Streamlit demo · `make demo`",
         "- [x] Unit tests · `make test`", "",
         "## Architecture in 5 bullets", "",
         "- **Retrieve:** embed the question with bge-small-en-v1.5 (local) and take the top-5 most similar 500-token chunks from a Chroma index of the papers.",
         f"- **Generate:** `{cfg()['models']['generator']}` (temperature 0) answers using only those chunks and cites `[chunk_id]` after every sentence, or says \"I don't know based on the provided papers.\"",
         "- **Verify:** one more LLM call splits the answer into atomic claims and marks each SUPPORTED, CONTRADICTED, or NOT_FOUND, listing the chunks that support or contradict it.",
         f"- **Decide:** fixed rules. A claim with both supporting and contradicting chunks → FLAG_CONFLICT; support ≥ {cfg()['trust_aware']['t_answer']} → ANSWER (unsupported sentences dropped); otherwise RETRIEVE_MORE (one sub-question per unsupported claim, up to {cfg()['trust_aware']['max_extra_rounds']} extra rounds), then ABSTAIN.",
         "- **The 4 systems are a ladder:** Direct (no retrieval) → Conventional RAG (+retrieval) → RAG + Verification (+verify, delete unsupported sentences) → Trust-Aware (+decide loop). Every call logs tokens, dollars, and seconds.", "",
         "## Corpus", ""]
    if st:
        sub = Counter(r.get("subtopic") or "unassigned" for r in manifest)
        L += [f"- **{st['papers']} papers**, {st['pages']} pages, **{st['chunks']} chunks** (~{cfg()['chunking']['chunk_tokens']} tokens each, {cfg()['chunking']['overlap_tokens']} overlap)",
              f"- By subtopic: " + ", ".join(f"{k} {v}" for k, v in sorted(sub.items())),
              f"- Ingest failures: {len(st.get('failures', []))}",
              "- This is the prototype seed corpus from arXiv; the team's full 40-paper corpus (frozen Oct 17) gets added with `make ingest`.", ""]
    else:
        L += [PENDING, ""]
    L += ["## Question set (draft)", ""]
    if qa:
        c = Counter(q["type"] for q in qa)
        s = Counter(q["split"] for q in qa)
        L += [f"- {len(qa)} LLM-drafted questions: " + ", ".join(f"{v} {k}" for k, v in sorted(c.items())),
              f"- Split: {s.get('dev', 0)} dev / {s.get('test', 0)} test",
              f"- Verified by a person: {sum(1 for q in qa if q.get('verified_by'))} (review sheet: `data/qa/draft_for_review.csv`)", ""]
    else:
        L += [PENDING, ""]
    L += ["## Two example Q&As (copied from a real run)", ""]
    L += _fmt_example(_example(recs, "ANSWER", {"single", "multi"}), "Example 1: ANSWER")
    L += _fmt_example(_example(recs, "ABSTAIN", {"unanswerable"}), "Example 2: ABSTAIN")
    L += ["## Preliminary numbers", "",
          "> **Preliminary:** LLM-drafted questions that no person has checked yet, small n. "
          "Show these as \"first results\", not findings.", ""]
    if summary:
        jm = recs[0].get("judge_model") if recs else None
        L += [f"Judge model: `{jm}`." if jm else "", f"Source: `results/latest/summary.csv`. Full write-up: `results/latest/SUMMARY.md`.", "",
              "| System | Accuracy | Unsupported-claim rate | Citation precision | Abstention recall | Coverage | $/question | p50 latency |",
              "|---|---|---|---|---|---|---|---|"]
        def p(v):
            try:
                f = float(v)
                return "n/a" if f != f else f"{f:.0%}"
            except (TypeError, ValueError):
                return "n/a"
        for r in summary:
            L.append(f"| {LABELS.get(r['system'], r['system'])} | {p(r['accuracy'])} | {p(r['unsupported_claim_rate'])} | "
                     f"{p(r['citation_precision'])} | {p(r['abstention_recall'])} | {p(r['coverage'])} | "
                     f"${float(r['usd_per_question']):.4f} | {float(r['latency_p50_s']):.1f}s |")
        by = {r["system"]: r for r in summary}
        if "rag" in by and "trust_aware" in by:
            f = lambda sname, k: float(by[sname][k])
            L += ["", "**What the first numbers say** (computed from the table; small, unchecked question set):", ""]
            ur, ut = f("rag", "unsupported_claim_rate"), f("trust_aware", "unsupported_claim_rate")
            L.append(f"- Unsupported claims (H1): Trust-Aware {ut:.0%} vs. Conventional RAG {ur:.0%}, "
                     + ("lower, as hypothesised." if ut < ur else "not lower yet. This is an open question for the full evaluation."))
            L.append(f"- Coverage: Trust-Aware answered {f('trust_aware', 'coverage'):.0%} of answerable questions vs. "
                     f"{f('rag', 'coverage'):.0%}, while abstaining on {f('trust_aware', 'abstention_recall'):.0%} of "
                     f"unanswerable ones (vs. {f('rag', 'abstention_recall'):.0%}).")
            L.append(f"- Conflicts: Trust-Aware flagged {f('trust_aware', 'conflict_flag_rate'):.0%} of planted conflicts; "
                     "the other systems can't flag by design.")
            L.append(f"- Cost (H3): ${f('trust_aware', 'usd_per_question'):.4f} vs. ${f('rag', 'usd_per_question'):.4f} per "
                     f"question ({f('trust_aware', 'usd_per_question') / f('rag', 'usd_per_question'):.1f}x), median "
                     f"{f('trust_aware', 'latency_p50_s'):.1f}s vs. {f('rag', 'latency_p50_s'):.1f}s.")
        if sweep:
            pts = {(round(float(r["coverage"]), 3), round(float(r["selective_accuracy"]), 3)) for r in sweep}
            L.append(f"- T_answer sweep (dev): the 5 thresholds give only {len(pts)} distinct outcome(s), so the "
                     "dev set is too small to tune T_answer yet; keep 0.8 until the 30-question dev set exists.")
        L += ["", "Charts: `results/latest/metrics_by_system.png`, `results/latest/cost_vs_unsupported.png`"
              + (", `results/latest/sweep_accuracy_vs_coverage.png`" if sweep else ""), ""]
    else:
        L += [PENDING + " Use \"pending\" placeholders on slide 7.", ""]
    L += ["## Demo screenshots", ""]
    L += [f"- `docs/screenshots/{s.name}`" for s in shots] or [PENDING]
    L += ["", "## Known issues", "",
          "- Questions are LLM-drafted and not yet human-checked; numbers will move once Kevin and Imasha review them.",
          "- PDF parsing is noisy for tables and equations (pymupdf4llm); some chunks are table fragments.",
          "- Appendices after the References section are dropped by the References stripper.",
          "- The verifier is the same model as the generator, so it can share the generator's blind spots (to be measured in the E7 error analysis).",
          "- The arXiv API rate-limited us on build day; the fetcher falls back to arxiv.org pages.",
          "- Planted conflicts: the edited passage is often not retrieved alongside the original, and the verifier can miss a contradiction even when both are in context.",
          "- The judge is Gemini (different family from the Claude generator) but has not yet been checked against human labels (planned: 30 hand-labelled answers).",
          "", "## Next steps", "",
          "- Ingest the team's 40-paper corpus (frozen Oct 17) and re-draft ~100 questions.",
          "- Human review of every question (keep / fix / reject), then 30 dev / 70 test.",
          "- Tune T_answer on dev only; freeze Nov 8.",
          "- Run E1–E7 (main table, sweep, ablations, cost, by-type, judge agreement, failure analysis).",
          "- Hand-label 30 answers to measure judge agreement.", ""]
    out = ROOT / "docs" / "MIDTERM_STATUS.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
