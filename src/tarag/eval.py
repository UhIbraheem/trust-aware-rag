"""Run every question through every system, judge the answers, and summarise.

python -m tarag.eval --systems all --qa data/qa/draft.jsonl --split all
python -m tarag.eval --sweep          # T_answer sweep on the dev split (trust_aware only)

Outputs results/<timestamp>/{per_question.jsonl, summary.csv, *.png, SUMMARY.md}
and copies the run to results/latest/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from tarag import llm
from tarag.config import cfg, has_key, path
from tarag.decide import ABSTAIN, FLAG_CONFLICT
from tarag.store import get_chunks, stats
from tarag.systems import LABELS, SYSTEMS, run
from tarag.verify import citations, split_sentences

SWEEP_T = [0.6, 0.7, 0.8, 0.9, 1.0]
ANSWERABLE = {"single", "multi", "conflict"}


# ---------------------------------------------------------------- judge
def _provider(model: str) -> str:
    if model.startswith("gemini/"):
        return "gemini"
    if model.startswith(("gpt-", "openai/", "o1", "o3", "o4")):
        return "openai"
    if model.startswith(("claude", "anthropic/")):
        return "anthropic"
    return model.split("/", 1)[0]


KEY_ENV = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def judge_model() -> tuple[str, bool]:
    """Return (model, independent). Independent=False means the judge is the generator's model family."""
    judge, gen = cfg()["models"]["judge"], cfg()["models"]["generator"]
    key = KEY_ENV.get(_provider(judge))
    if key is None or has_key(key):
        return judge, _provider(judge) != _provider(gen)
    return gen, False


def warn_judge() -> None:
    model, indep = judge_model()
    if not indep:
        want = cfg()["models"]["judge"]
        bar = "!" * 78
        print(f"\n{bar}\n!!  WARNING: the JUDGE is {model}, the same model family as the generator.\n"
              f"!!  Scores may be biased (the system grades itself). To use {want} as an\n"
              f"!!  independent judge, add {KEY_ENV.get(_provider(want), 'its API key')} to .env.\n{bar}\n",
              file=sys.stderr)


def _cited_sentences(answer: str) -> tuple[str, int]:
    lines, n = [], 0
    for i, s in enumerate(split_sentences(answer), 1):
        ids = citations(s)
        if ids:
            lines.append(f"[S{i}] {s}\n      cites: {', '.join(ids)}")
            n += len(ids)
    return "\n".join(lines) or "(no citations)", n


JUDGE_ENABLED = True


def preflight_judge() -> None:
    """One tiny judge call so a bad key fails the run up front instead of producing all-n/a tables."""
    model, _ = judge_model()
    try:
        llm.complete("Reply with the single word OK.", model=model, purpose="judge_preflight", max_tokens=256)
    except llm.BudgetExceeded:
        raise
    except Exception as e:
        raise SystemExit(f"\nJudge preflight failed for {model}: {e.__class__.__name__}: {str(e)[:300]}\n"
                         f"Check {KEY_ENV.get(_provider(model), 'the API key')} in .env, or run with --no-judge and "
                         "re-score later with --rejudge <results dir>.")


def judge(q: dict, r) -> dict:
    """Score one Result. Abstentions are scored by rule; everything else by the judge LLM."""
    answerable = q["type"] in ANSWERABLE
    out = {"correctness": None, "n_claims": 0, "n_unsupported": 0, "n_citations": 0,
           "n_citations_ok": 0, "judge_cost_usd": 0.0, "judge_error": None}
    abstained = r.decision == ABSTAIN
    if abstained or not r.answer.strip():
        out["correctness"] = ("abstained" if abstained else "wrong") if answerable else (
            "correct" if abstained else "wrong")
        return out
    if not JUDGE_ENABLED:
        out["judge_error"] = "skipped (--no-judge)"
        return out
    gold = get_chunks(q.get("gold_chunk_ids", []))
    gold_ctx = "\n\n".join(f"[{h.chunk_id}] {h.text}" for h in gold) or "(none: question is not answerable from the corpus)"
    retrieved = "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in r.contexts) or "(the system retrieved nothing)"
    cited, _ = _cited_sentences(r.answer)
    model, _ = judge_model()
    text = llm.prompt("judge", question=q["question"],
                      gold_answer=q["gold_answer"] or "None. The question is NOT answerable from the papers; "
                                                      "the correct behaviour is to say so.",
                      gold_context=gold_ctx, retrieved_context=retrieved, answer=r.answer,
                      cited_sentences=cited)
    try:
        # Gemini 3 reasons before answering and those tokens count as output, so leave headroom.
        d, calls = llm.complete_json(text, model=model, purpose="judge", max_tokens=8192)
    except llm.BudgetExceeded:
        raise
    except Exception as e:
        out["judge_error"] = str(e)[:200]
        return out
    out["judge_cost_usd"] = sum(c.cost_usd for c in calls)
    corr = str(d.get("correctness", "")).lower().strip()
    out["correctness"] = corr if corr in {"correct", "partial", "wrong"} else "wrong"
    if not answerable:
        out["correctness"] = "wrong"  # answered an unanswerable question
    claims = d.get("claims") or []
    out["n_claims"] = len(claims)
    out["n_unsupported"] = sum(not bool(c.get("supported")) for c in claims)
    cites = d.get("citations") or []
    valid = {h["chunk_id"] for h in r.contexts}
    cites = [c for c in cites if c.get("chunk_id") in valid]
    out["n_citations"] = len(cites)
    out["n_citations_ok"] = sum(bool(c.get("supports")) for c in cites)
    return out


# ---------------------------------------------------------------- running
def load_qa(qa_path: str, split: str) -> list[dict]:
    rows = [json.loads(line) for line in open(qa_path) if line.strip()]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def _one(q: dict, system: str, t_answer: float | None) -> dict:
    index = "conflict" if q["type"] == "conflict" else "main"
    r = run(system, q["question"], index=index, t_answer=t_answer)
    j = judge(q, r) if r.decision != "ERROR" else {"correctness": None}
    rec = {"id": q["id"], "type": q["type"], "split": q["split"], "system": system, "index": index,
           "t_answer": t_answer if system == "trust_aware" else None,
           "question": q["question"], "gold_answer": q["gold_answer"], **r.to_dict(), **j}
    rec["judge_model"] = judge_model()[0]
    rec.pop("contexts")
    rec["context_ids"] = [h["chunk_id"] for h in r.to_dict()["contexts"]]
    print(f"  {q['id']:>5} {system:<12} {r.decision:<14} {str(j.get('correctness')):<10} "
          f"${r.cost_usd:.4f} {r.latency_s:5.1f}s" + (f"  !! {r.error}" if r.error else ""))
    return rec


def run_all(qs: list[dict], systems: list[str], workers: int, t_answer: float | None = None) -> list[dict]:
    jobs = [(q, s) for q in qs for s in systems]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda qs_: _one(qs_[0], qs_[1], t_answer), jobs))


# ---------------------------------------------------------------- metrics
def _rate(num: float, den: float) -> float:
    return float(num) / den if den else float("nan")


def metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system in [s for s in SYSTEMS if s in set(df.system)]:
        d = df[(df.system == system) & (df.decision != "ERROR")]
        ans = d[d.type.isin(ANSWERABLE)]
        una = d[d.type == "unanswerable"]
        abst = d.decision == ABSTAIN
        answered = d[~abst]
        conf = d[d.type == "conflict"]
        nonconf = d[d.type != "conflict"]
        rows.append({
            "system": system,
            "label": LABELS[system],
            "n_questions": len(d),
            "n_errors": int((df[df.system == system].decision == "ERROR").sum()),
            "accuracy": _rate((ans.correctness == "correct").sum(), len(ans)),
            "partial_rate": _rate((ans.correctness == "partial").sum(), len(ans)),
            "selective_accuracy": _rate((ans.correctness == "correct").sum(),
                                        (ans.decision != ABSTAIN).sum()),
            "unsupported_claim_rate": _rate(answered.n_unsupported.sum(), answered.n_claims.sum()),
            "citation_precision": _rate(answered.n_citations_ok.sum(), answered.n_citations.sum()),
            "abstention_precision": _rate(((d.type == "unanswerable") & abst).sum(), abst.sum()),
            "abstention_recall": _rate((una.decision == ABSTAIN).sum(), len(una)),
            "coverage": _rate((ans.decision != ABSTAIN).sum(), len(ans)),
            "conflict_flag_rate": _rate((conf.decision == FLAG_CONFLICT).sum(), len(conf)),
            "false_conflict_rate": _rate((nonconf.decision == FLAG_CONFLICT).sum(), len(nonconf)),
            "avg_tokens": d.tokens.mean(),
            "usd_per_question": d.cost_usd.mean(),
            "latency_p50_s": d.latency_s.quantile(0.5),
            "latency_p95_s": d.latency_s.quantile(0.95),
            "avg_rounds": d.rounds.mean(),
        })
    return pd.DataFrame(rows)


def by_type(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.decision != "ERROR"]
    g = d.groupby(["type", "system"])
    return pd.DataFrame({
        "n": g.size(),
        "correct": g.apply(lambda x: (x.correctness == "correct").mean(), include_groups=False),
        "abstained": g.apply(lambda x: (x.decision == ABSTAIN).mean(), include_groups=False),
        "flagged_conflict": g.apply(lambda x: (x.decision == FLAG_CONFLICT).mean(), include_groups=False),
    }).reset_index()


# ---------------------------------------------------------------- charts
# First four slots of the dataviz skill's validated categorical palette (light mode).
SERIES = {"direct": "#2a78d6", "rag": "#eb6834", "rag_verify": "#1baf7a", "trust_aware": "#eda100"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax, fig):
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_metrics(m: pd.DataFrame, out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [("accuracy", "Accuracy"), ("unsupported_claim_rate", "Unsupported-claim\nrate (lower = better)"),
            ("citation_precision", "Citation\nprecision"), ("abstention_recall", "Abstention recall\n(unanswerable)"),
            ("coverage", "Coverage\n(answerable)")]
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    _style(ax, fig)
    n = len(m)
    width = 0.8 / n
    x = np.arange(len(cols))
    for i, row in enumerate(m.itertuples()):
        vals = [getattr(row, c) for c, _ in cols]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, [0 if np.isnan(v) else v for v in vals], width * 0.92,
                      color=SERIES[row.system], label=row.label, edgecolor=SURFACE, linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.015,
                    "n/a" if np.isnan(v) else f"{v:.0%}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(x, [lab for _, lab in cols], color=INK, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Metrics by system (preliminary, unverified questions)", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, ncol=n, loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=8.5,
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "metrics_by_system.png", facecolor=SURFACE)
    plt.close(fig)


def chart_cost(m: pd.DataFrame, out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    _style(ax, fig)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    for i, row in enumerate(m.itertuples()):
        if np.isnan(row.unsupported_claim_rate):
            continue
        ax.scatter(row.usd_per_question * 100, row.unsupported_claim_rate, s=90, color=SERIES[row.system],
                   edgecolor=SURFACE, linewidth=2, zorder=3, label=row.label)
        # Alternate labels above/below so neighbouring systems don't collide.
        dy = 10 if i % 2 == 0 else -16
        ax.annotate(row.label, (row.usd_per_question * 100, row.unsupported_claim_rate),
                    textcoords="offset points", xytext=(6, dy), fontsize=8.5, color=INK)
    ax.set_xlabel("Cost per question (US cents)", color=INK2, fontsize=9)
    ax.set_ylabel("Unsupported-claim rate", color=INK2, fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_title("Cost vs. unsupported-claim rate", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="best")
    fig.tight_layout()
    fig.savefig(out / "cost_vs_unsupported.png", facecolor=SURFACE)
    plt.close(fig)


def chart_sweep(sw: pd.DataFrame, out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    _style(ax, fig)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.plot(sw.coverage, sw.selective_accuracy, color=SERIES["trust_aware"], linewidth=2, zorder=2)
    ax.scatter(sw.coverage, sw.selective_accuracy, s=70, color=SERIES["trust_aware"], edgecolor=SURFACE,
               linewidth=2, zorder=3)
    # Thresholds that land on the same point share one label (e.g. "T=0.8–1.0").
    groups: dict[tuple, list[float]] = {}
    for row in sw.itertuples():
        groups.setdefault((round(row.coverage, 4), round(row.selective_accuracy, 4)), []).append(row.t_answer)
    max_cov = max(cov for cov, _ in groups)
    for (cov, acc), ts in groups.items():
        label = f"T={ts[0]:.1f}" if len(ts) == 1 else f"T={min(ts):.1f}–{max(ts):.1f}"
        right = cov == max_cov  # rightmost point labels below-right, others above-left, so labels never touch
        ax.annotate(label, (cov, acc), textcoords="offset points", xytext=(8, -16) if right else (-10, 10),
                    fontsize=8.5, color=INK, ha="left" if right else "right")
    ax.set_xlabel("Coverage (share of answerable dev questions answered)", color=INK2, fontsize=9)
    ax.set_ylabel("Accuracy on answered questions", color=INK2, fontsize=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Trust-Aware RAG: accuracy vs. coverage over T_answer (dev)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out / "sweep_accuracy_vs_coverage.png", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- SUMMARY.md
def _pct(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0%}"


def write_summary(out, m: pd.DataFrame, bt: pd.DataFrame, df: pd.DataFrame, qa_path: str, split: str) -> None:
    model, indep = judge_model()
    from pathlib import Path
    from tarag.config import ROOT
    try:
        qa_path = str(Path(qa_path).resolve().relative_to(ROOT))
    except ValueError:
        pass
    st = stats("main")
    counts = df.drop_duplicates("id").type.value_counts().to_dict()
    lines = [
        "# Preliminary results",
        "",
        f"_Run: {out.name} · questions: `{qa_path}` (split: {split}) · generator/verifier: "
        f"`{cfg()['models']['generator']}` · judge: `{model}` · T_answer = {cfg()['trust_aware']['t_answer']}_",
        "",
        "> **These are preliminary numbers.** The questions were drafted by an LLM and have **not yet been "
        "checked by a person**, the set is small, and each number can swing a lot with a few questions. "
        "Use them to show the pipeline works, not as findings.",
        "",
    ]
    n_jerr = int(df.judge_error.notna().sum()) if "judge_error" in df else 0
    if n_jerr:
        lines += [f"> **Warning: {n_jerr} answers were not scored by the judge** (see `judge_error` in "
                  "per_question.jsonl). Accuracy, unsupported-claim rate, and citation precision are "
                  "incomplete. Re-score with `python -m tarag.eval --rejudge <this results folder>`.", ""]
    if not indep:
        lines += ["> **Warning: the judge is the same model family as the generator** (the judge's API key "
                  "was not set), so the system is partly grading itself. Re-score with an independent judge "
                  "before quoting any number.", ""]
    lines += [
        f"**Corpus:** {st.get('papers', 0)} papers, {st.get('chunks', 0)} chunks. "
        f"**Questions:** {len(df.drop_duplicates('id'))} "
        f"({', '.join(f'{v} {k}' for k, v in sorted(counts.items()))}).",
        "",
        "## Main table",
        "",
        "| System | Accuracy | Unsupported-claim rate | Citation precision | Abstention recall | Abstention precision | Coverage | Conflict flag rate | $/question | Latency p50 / p95 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in m.itertuples():
        lines.append(f"| {r.label} | {_pct(r.accuracy)} | {_pct(r.unsupported_claim_rate)} | "
                     f"{_pct(r.citation_precision)} | {_pct(r.abstention_recall)} | {_pct(r.abstention_precision)} | "
                     f"{_pct(r.coverage)} | {_pct(r.conflict_flag_rate)} | ${r.usd_per_question:.4f} | "
                     f"{r.latency_p50_s:.1f}s / {r.latency_p95_s:.1f}s |")
    lines += [
        "",
        "## What the columns mean (plain English)",
        "",
        "- **Accuracy**: of the questions that *do* have an answer in the papers, the share the judge marked fully correct. Saying \"I don't know\" counts as not correct.",
        "- **Unsupported-claim rate** (our hallucination measure): split every answer into small factual claims; this is the share of claims that nothing in the papers backs up. **Lower is better.**",
        "- **Citation precision**: when an answer cites a passage, how often that passage really says what the sentence claims.",
        "- **Abstention recall**: of the questions the papers *can't* answer, how often the system correctly said it didn't know.",
        "- **Abstention precision**: of all the times the system said \"I don't know\", how often that was the right call.",
        "- **Coverage**: of the answerable questions, how often the system gave an answer at all (instead of abstaining). Always read it next to accuracy: a system that abstains on everything is never wrong but useless.",
        "- **Conflict flag rate**: of the planted-conflict questions, how often the system noticed the contradicting passage.",
        "- **$/question, latency**: the price of the extra checking (generation-side only; judge cost excluded).",
        "",
        "## Plain-English readout (generated from the table above)",
        "",
    ]
    def get(s, c):
        x = m[m.system == s]
        return None if x.empty else float(x[c].iloc[0])
    rag_u, ta_u = get("rag", "unsupported_claim_rate"), get("trust_aware", "unsupported_claim_rate")
    if rag_u is not None and ta_u is not None and not (np.isnan(rag_u) or np.isnan(ta_u)):
        rel = "lower than" if ta_u < rag_u else ("the same as" if ta_u == rag_u else "higher than")
        lines.append(f"- **H1 (fewer unsupported claims):** Trust-Aware RAG's unsupported-claim rate was {_pct(ta_u)}, "
                     f"{rel} Conventional RAG's {_pct(rag_u)}.")
    rag_r, ta_r = get("rag", "abstention_recall"), get("trust_aware", "abstention_recall")
    rag_c, ta_c = get("rag", "coverage"), get("trust_aware", "coverage")
    if None not in (rag_r, ta_r, rag_c, ta_c):
        lines.append(f"- **H2 (better abstention without losing coverage):** on unanswerable questions Trust-Aware RAG "
                     f"abstained {_pct(ta_r)} of the time vs. {_pct(rag_r)} for Conventional RAG; on answerable "
                     f"questions its coverage was {_pct(ta_c)} vs. {_pct(rag_c)}.")
    rag_d, ta_d = get("rag", "usd_per_question"), get("trust_aware", "usd_per_question")
    rag_l, ta_l = get("rag", "latency_p50_s"), get("trust_aware", "latency_p50_s")
    if None not in (rag_d, ta_d, rag_l, ta_l) and rag_d > 0:
        lines.append(f"- **H3 (bounded cost):** Trust-Aware RAG cost ${ta_d:.4f} per question vs. ${rag_d:.4f} "
                     f"({ta_d / rag_d:.1f}x) and took a median {ta_l:.1f}s vs. {rag_l:.1f}s.")
    lines += ["- With this few questions, differences of a few points are within noise.", "",
              "## By question type", "", "| Type | System | n | Correct | Abstained | Flagged conflict |",
              "|---|---|---|---|---|---|"]
    for r in bt.itertuples():
        lines.append(f"| {r.type} | {LABELS[r.system]} | {r.n} | {_pct(r.correct)} | {_pct(r.abstained)} | "
                     f"{_pct(r.flagged_conflict)} |")
    n_err = int((df.decision == "ERROR").sum())
    lines += ["", "## Charts", "", "![Metrics by system](metrics_by_system.png)", "",
              "![Cost vs unsupported-claim rate](cost_vs_unsupported.png)", "",
              f"_Errors (excluded from metrics): {n_err}. Total generation spend this run: "
              f"${df.cost_usd.sum():.2f}; judge spend: ${df.judge_cost_usd.fillna(0).sum():.2f}._", ""]
    (out / "SUMMARY.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- main
def _copy_latest(out) -> None:
    latest = path("results") / "latest"
    keep = {f.name: f.read_bytes() for f in latest.glob("sweep*")} if latest.exists() else {}
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out, latest)
    for name, data in keep.items():
        if not (latest / name).exists():
            (latest / name).write_bytes(data)


def summarize_run(out, recs: list[dict], qa_path: str, split: str) -> pd.DataFrame:
    with open(out / "per_question.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    df = pd.DataFrame(recs)
    m = metrics(df)
    m.to_csv(out / "summary.csv", index=False)
    bt = by_type(df)
    bt.to_csv(out / "by_type.csv", index=False)
    chart_metrics(m, out)
    chart_cost(m, out)
    write_summary(out, m, bt, df, qa_path, split)
    _copy_latest(out)
    print("\n" + m.drop(columns=["label"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWrote {out} and results/latest/")
    return m


def summarize_sweep(out, recs: list[dict]) -> pd.DataFrame:
    with open(out / "sweep_per_question.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    rows = []
    for t in sorted({r["t_answer"] for r in recs}):
        mm = metrics(pd.DataFrame([r for r in recs if r["t_answer"] == t])).iloc[0].to_dict()
        rows.append({"t_answer": t, **{k: mm[k] for k in ("accuracy", "selective_accuracy", "coverage",
                                                            "unsupported_claim_rate", "abstention_recall",
                                                            "usd_per_question")},
                     "n_unjudged": sum(1 for r in recs if r["t_answer"] == t and r.get("judge_error"))})
    sw = pd.DataFrame(rows)
    sw.to_csv(out / "sweep.csv", index=False)
    chart_sweep(sw, out)
    latest = path("results") / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    for f in ("sweep.csv", "sweep_accuracy_vs_coverage.png"):
        shutil.copy(out / f, latest / f)
    print(sw.to_string(index=False))
    print(f"\nWrote {out} (and copied sweep files to results/latest/)")
    return sw


def rejudge(run_dir, qa_path: str, workers: int, only_missing: bool = False) -> None:
    """Re-score saved answers with the judge. Only runs that errored last time are re-generated."""
    from types import SimpleNamespace
    sweep = (run_dir / "sweep_per_question.jsonl").exists()
    src = run_dir / ("sweep_per_question.jsonl" if sweep else "per_question.jsonl")
    recs = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    qa = {q["id"]: q for q in load_qa(qa_path, "all")}
    keys = ("correctness", "n_claims", "n_unsupported", "n_citations", "n_citations_ok", "judge_cost_usd",
            "judge_error")

    def one(rec):
        if rec["decision"] == "ERROR":  # transient failure last time: re-run just this one
            print(f"  {rec['id']:>5} {rec['system']:<12} re-running (was ERROR: {str(rec.get('error'))[:60]})")
            return _one(qa[rec["id"]], rec["system"], rec.get("t_answer"))
        if only_missing and not rec.get("judge_error"):
            return rec
        ctx = [h.as_dict() for h in get_chunks(rec.get("context_ids", []), index=rec.get("index", "main"))]
        r = SimpleNamespace(decision=rec["decision"], answer=rec["answer"], contexts=ctx)
        j = judge(qa[rec["id"]], r)
        rec.update({k: j.get(k) for k in keys})
        rec["judge_model"] = judge_model()[0]
        print(f"  {rec['id']:>5} {rec['system']:<12} {rec['decision']:<14} {str(j.get('correctness')):<10}"
              + (f"  !! {j['judge_error']}" if j.get("judge_error") else ""))
        return rec

    print(f"Re-judging {len(recs)} saved answers in {run_dir}")
    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(one, recs))
    if sweep:
        summarize_sweep(run_dir, recs)
    else:
        summarize_run(run_dir, recs, qa_path, "all")


def main() -> None:
    global JUDGE_ENABLED
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="all", help="comma list or 'all'")
    ap.add_argument("--qa", default=str(path("qa_dir") / "draft.jsonl"))
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--sweep", action="store_true", help="T_answer sweep on dev (trust_aware only)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--no-judge", action="store_true", help="generate answers only; score later with --rejudge")
    ap.add_argument("--rejudge", default=None, help="results folder to re-score without re-running systems")
    ap.add_argument("--only-missing", action="store_true", help="with --rejudge: only rows whose judging failed")
    a = ap.parse_args()

    warn_judge()
    if a.no_judge:
        JUDGE_ENABLED = False
    else:
        preflight_judge()
    if a.rejudge:
        from pathlib import Path
        rejudge(Path(a.rejudge).resolve(), a.qa, a.workers, a.only_missing)
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if a.sweep:
        qs = load_qa(a.qa, "dev")[: a.limit]
        out = path("results") / f"{stamp}-sweep"
        out.mkdir(parents=True)
        recs = []
        for t in SWEEP_T:
            print(f"\n== T_answer = {t} ({len(qs)} dev questions) ==")
            recs += run_all(qs, ["trust_aware"], a.workers, t_answer=t)
        summarize_sweep(out, recs)
        return

    systems = SYSTEMS if a.systems == "all" else [s.strip() for s in a.systems.split(",")]
    qs = load_qa(a.qa, a.split)[: a.limit]
    print(f"Evaluating {len(qs)} questions x {len(systems)} systems")
    recs = run_all(qs, systems, a.workers)
    out = path("results") / stamp
    out.mkdir(parents=True)
    summarize_run(out, recs, a.qa, a.split)
    warn_judge()


if __name__ == "__main__":
    main()
