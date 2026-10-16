"""Streamlit demo: streamlit run app.py"""
from __future__ import annotations

import html
import json

import streamlit as st

from tarag.config import ROOT, cfg, has_key
from tarag.llm import total_spend
from tarag.store import stats
from tarag.systems import LABELS, SYSTEMS, run

st.set_page_config(page_title="Trust-Aware RAG", page_icon="🔎", layout="wide")

BADGE = {"ANSWER": ("#1a7f37", "ANSWER"), "ABSTAIN": ("#9a6700", "ABSTAIN"),
         "FLAG_CONFLICT": ("#8250df", "FLAG CONFLICT"), "ERROR": ("#cf222e", "ERROR")}
VERDICT = {"SUPPORTED": "🟢 Supported", "NOT_FOUND": "🟡 Not found", "CONTRADICTED": "🔴 Contradicted"}

st.markdown("""
<style>
.badge {display:inline-block; padding:2px 10px; border-radius:999px; color:#fff; font-weight:600;
        font-size:0.8rem; letter-spacing:0.03em;}
.meta {color:#6e7781; font-size:0.85rem;}
.answer {font-size:1.02rem; line-height:1.55;}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def corpus_stats(index: str) -> dict:
    try:
        return stats(index)
    except Exception as e:
        return {"chunks": 0, "papers": 0, "error": str(e)}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Corpus")
    index = st.radio("Index", ["main", "conflict"], horizontal=True,
                     help="'conflict' = main corpus + planted contradicting passages")
    s = corpus_stats(index)
    c1, c2 = st.columns(2)
    c1.metric("Papers", s.get("papers", 0))
    c2.metric("Chunks", s.get("chunks", 0))
    stats_file = ROOT / "data" / "corpus_stats.json"
    if stats_file.exists():
        st.caption(f"{json.loads(stats_file.read_text()).get('pages', '?')} pages ingested")
    if s.get("paper_titles"):
        with st.expander("Papers in the index"):
            for pid, title in sorted(s["paper_titles"].items()):
                st.markdown(f"**{pid}** {title}")
    st.divider()
    st.header("Settings")
    t_answer = st.slider("T_answer (Trust-Aware only)", 0.5, 1.0, float(cfg()["trust_aware"]["t_answer"]), 0.05)
    st.caption(f"Generator / verifier: `{cfg()['models']['generator']}`")
    st.caption(f"Spend so far: ${total_spend():.2f} of ${cfg()['budget']['max_usd']:.0f} cap")
    if not has_key("ANTHROPIC_API_KEY"):
        st.error("ANTHROPIC_API_KEY is not set in .env")

# ---------------------------------------------------------------- main
st.title("Trust-Aware Adaptive RAG")
st.caption("Group 8 · Trust Issues · CAP 5602 · Retrieve → Generate → Verify → Decide")

choice = st.selectbox("System", ["Compare all 4"] + [LABELS[x] for x in SYSTEMS], index=0)
question = st.text_input("Ask a question about the papers",
                         placeholder="e.g. How does Self-RAG decide when to retrieve?")
go = st.button("Ask", type="primary", disabled=not question.strip())


def render(r, compact: bool = False) -> None:
    color, label = BADGE.get(r.decision, ("#57606a", r.decision))
    st.markdown(f"<span class='badge' style='background:{color}'>{label}</span>", unsafe_allow_html=True)
    if r.error:
        st.error(r.error)
    st.markdown(f"<div class='answer'>{html.escape(r.answer or '(no sentences survived verification)').replace(chr(10), '<br>')}</div>",
                unsafe_allow_html=True)
    if r.trust_report:
        st.info(f"Trust report: {r.trust_report}")
    st.markdown(f"<div class='meta'>${r.cost_usd:.4f} · {r.latency_s:.1f}s · {r.tokens:,} tokens · "
                f"{r.rounds} round(s)</div>", unsafe_allow_html=True)
    if r.claims:
        st.markdown("**Per-claim verdicts**")
        st.dataframe([{"Claim": c["claim"], "Verdict": VERDICT[c["verdict"]],
                       "Supporting": ", ".join(c["supporting"]), "Contradicting": ", ".join(c["contradicting"])}
                      for c in r.claims], hide_index=True, use_container_width=True)
    if r.contexts:
        cited = set(r.citations)
        st.markdown(f"**Retrieved chunks** ({len(r.contexts)}; cited ones marked ★)")
        for h in r.contexts:
            star = "★ " if h["chunk_id"] in cited else ""
            with st.expander(f"{star}[{h['chunk_id']}] {h['title'][:70]} · {h['section'][:40]}"):
                st.caption(f"similarity {h['score']:.3f}" if h.get("score") else "added by retrieve-more")
                st.write(h["text"])
    if not compact and r.trace:
        with st.expander("Pipeline trace"):
            st.json(r.trace)


if go:
    if choice == "Compare all 4":
        cols = st.columns(4)
        for col, sysname in zip(cols, SYSTEMS):
            with col:
                st.subheader(LABELS[sysname])
                with st.spinner("Running..."):
                    render(run(sysname, question, index=index, t_answer=t_answer), compact=True)
    else:
        sysname = {v: k for k, v in LABELS.items()}[choice]
        with st.spinner(f"Running {choice}..."):
            render(run(sysname, question, index=index, t_answer=t_answer))
