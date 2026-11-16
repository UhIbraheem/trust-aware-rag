"""Streamlit demo: streamlit run app.py  (or `make demo`)

Visual style borrows Flipdeck's "Aurora" glass look: a picture background, a
dim scrim, and frosted-glass panels. The picture lives in static/ and is served
by Streamlit's static file server (.streamlit/config.toml).
"""
from __future__ import annotations

import html
import json
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from tarag.config import ROOT, cfg, has_key
from tarag.llm import total_spend
from tarag.store import stats
from tarag.systems import LABELS, SYSTEMS, Result, run

st.set_page_config(page_title="Trust-Aware RAG", page_icon="🔎", layout="wide")

# ------------------------------------------------------------------ look
ACCENT = "#5fe0c7"
BADGE = {"ANSWER": ("#2fbf71", "ANSWER"), "ABSTAIN": ("#f2b24c", "ABSTAIN"),
         "FLAG_CONFLICT": ("#b39dfa", "FLAG CONFLICT"), "ERROR": ("#fb7185", "ERROR")}
VERDICT = {"SUPPORTED": ("#4ade80", "Supported"), "NOT_FOUND": ("#f7c25a", "Not found"),
           "CONTRADICTED": ("#fb7185", "Contradicted")}

st.markdown(f"""
<style>
:root {{
  --accent: {ACCENT};
  --glass: rgb(16 19 26 / 0.55);
  --glass-strong: rgb(16 19 26 / 0.74);
  --glass-border: rgb(255 255 255 / 0.14);
  --line: rgb(255 255 255 / 0.10);
  --ink: #f3f5f8; --ink-soft: #d3d9e2; --muted: #aab3c0;
  --shadow: inset 0 1px 0 rgb(255 255 255 / 0.07), 0 1px 2px rgb(0 0 0 / 0.2), 0 16px 36px -16px rgb(0 0 0 / 0.55);
}}
[data-testid="stApp"] {{
  background: linear-gradient(180deg, rgb(7 9 13 / 0.30), rgb(7 9 13 / 0.45)),
              url("app/static/aurora.webp") center / cover fixed, #0b161f;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
[data-testid="stSidebar"] > div:first-child {{
  background: var(--glass-strong); backdrop-filter: blur(28px) saturate(140%);
  -webkit-backdrop-filter: blur(28px) saturate(140%); border-right: 1px solid var(--glass-border);
}}
[data-testid="stSidebar"] {{ background: transparent; }}

/* glass panels */
.glass {{
  background: var(--glass); border: 1px solid var(--glass-border); border-radius: 22px;
  box-shadow: var(--shadow); backdrop-filter: blur(28px) saturate(140%);
  -webkit-backdrop-filter: blur(28px) saturate(140%); padding: 1.25rem 1.4rem; margin-bottom: 1rem;
  animation: rise .45s cubic-bezier(.22,1,.36,1) both;
}}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
@media (prefers-reduced-motion: reduce) {{ .glass {{ animation: none; }} }}
[data-testid="stExpander"] details, [data-testid="stAlert"] {{
  background: var(--glass) !important; border: 1px solid var(--glass-border) !important;
  border-radius: 16px !important; backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
}}
[data-testid="stTextInput"] input, [data-baseweb="select"] > div {{
  background: rgb(34 39 50 / 0.65) !important; border-radius: 14px !important;
  border: 1px solid var(--line) !important; backdrop-filter: blur(16px);
}}
[data-testid="stTextInput"] input {{ font-size: 1.02rem; padding: .7rem .9rem; }}
.stButton button {{ border-radius: 999px; border: 1px solid var(--glass-border);
  background: rgb(34 39 50 / 0.6); backdrop-filter: blur(16px); transition: transform .15s, box-shadow .15s; }}
.stButton button:hover {{ transform: translateY(-1px); border-color: var(--accent); }}
.stButton button[kind="primary"] {{ background: linear-gradient(180deg, {ACCENT}, #3fbfa6); color: #06201b;
  border: none; font-weight: 700; box-shadow: 0 8px 20px -8px rgb(95 224 199 / .55); }}

/* hero */
.hero h1 {{ font-size: 2.5rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: var(--ink); }}
.hero .sub {{ color: var(--ink-soft); margin: .2rem 0 .9rem; }}
.chips {{ display: flex; flex-wrap: wrap; gap: .45rem; align-items: center; }}
.chip {{ display: inline-flex; align-items: center; gap: .35rem; padding: .28rem .8rem; border-radius: 999px;
  background: rgb(34 39 50 / .62); border: 1px solid var(--glass-border); color: var(--ink); font-size: .85rem; font-weight: 600; }}
.chip.accent {{ border-color: rgb(95 224 199 / .55); color: var(--accent); }}
.arrow {{ color: var(--muted); }}
.kicker {{ color: var(--accent); font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }}

/* result */
.badge {{ display: inline-block; padding: .3rem .9rem; border-radius: 999px; color: #0b0f14; font-weight: 800;
  font-size: .8rem; letter-spacing: .06em; }}
.answer {{ font-size: 1.04rem; line-height: 1.65; color: var(--ink); margin-top: .8rem; }}
.answer .cite {{ color: var(--accent); font-weight: 600; font-size: .9em; }}
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: .6rem; margin-top: 1rem; }}
.stat {{ background: rgb(255 255 255 / .06); border: 1px solid var(--line); border-radius: 14px; padding: .55rem .8rem; }}
.stat .k {{ color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }}
.stat .v {{ color: var(--ink); font-size: 1.15rem; font-weight: 700; }}
table.claims {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
table.claims th {{ text-align: left; color: var(--muted); font-weight: 600; font-size: .75rem; text-transform: uppercase;
  letter-spacing: .07em; padding: .4rem .5rem; border-bottom: 1px solid var(--line); }}
table.claims td {{ padding: .5rem; border-bottom: 1px solid var(--line); color: var(--ink-soft); vertical-align: top; }}
table.claims td:nth-child(3) {{ white-space: nowrap; }}
.vdot {{ display: inline-block; width: .55rem; height: .55rem; border-radius: 50%; margin-right: .4rem; }}
.mono {{ font-family: ui-monospace, Menlo, monospace; font-size: .82rem; color: var(--ink); }}
.step {{ display: inline-flex; flex-direction: column; padding: .4rem .75rem; border-radius: 12px;
  background: rgb(255 255 255 / .06); border: 1px solid var(--line); min-width: 92px; }}
.step b {{ font-size: .8rem; color: var(--ink); }} .step span {{ font-size: .72rem; color: var(--muted); }}
.conflict {{ border-left: 3px solid #b39dfa; padding: .5rem .8rem; margin: .5rem 0; background: rgb(179 157 250 / .08); border-radius: 0 12px 12px 0; }}
.note {{ color: var(--muted); font-size: .82rem; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ demo presets
DEMOS = {
    "verified": dict(label="① Verified answer", mode="Trust-Aware RAG", index="main",
                     q="What does the CRAG retrieval evaluator do, and what actions can it trigger?",
                     blurb="Every claim checked against the papers, then answered."),
    "conflict": dict(label="② Planted conflict", mode="Conventional vs Trust-Aware", index="conflict",
                     q="According to the Corrective Retrieval Augmented Generation paper's related work section, "
                       "what is the key limitation of standard RAG methods that the passage highlights regarding retrieval quality?",
                     blurb="One passage edited to contradict the paper. Who notices?"),
    "abstain": dict(label="③ Missing evidence", mode="Trust-Aware RAG", index="main",
                    q="What learning rate and batch size did SeaKR use to fine-tune its retriever on MS MARCO?",
                    blurb="The papers don't say, so it searches more, then abstains."),
}
MODES = ["Trust-Aware RAG", "Conventional vs Trust-Aware", "Compare all 4"] + \
        [LABELS[s] for s in SYSTEMS if s != "trust_aware"]
MODE_SYSTEMS = {"Trust-Aware RAG": ["trust_aware"], "Conventional vs Trust-Aware": ["rag", "trust_aware"],
                "Compare all 4": list(SYSTEMS)} | {LABELS[s]: [s] for s in SYSTEMS}

st.session_state.setdefault("mode", MODES[0])
st.session_state.setdefault("index", "main")
st.session_state.setdefault("question", "")
st.session_state.setdefault("autorun", False)


def load_demo(key: str) -> None:
    d = DEMOS[key]
    st.session_state.update(mode=d["mode"], index=d["index"], question=d["q"], autorun=True)


@st.cache_data
def saved_runs() -> dict[tuple[str, str], dict]:
    """Recorded runs in demo_outputs/, keyed by (system, question): the fallback if the live API fails."""
    out = {}
    for f in sorted((ROOT / "demo_outputs").glob("*.json")):
        try:
            d = json.loads(f.read_text())
            out[(d["system"], d["question"].strip())] = d
        except Exception:
            continue
    return out


@st.cache_data(ttl=60)
def corpus_stats(index: str) -> dict:
    try:
        return stats(index)
    except Exception as e:
        return {"chunks": 0, "papers": 0, "error": str(e)}


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("<div class='kicker'>Corpus</div>", unsafe_allow_html=True)
    index = st.radio("Index", ["main", "conflict"], horizontal=True, key="index",
                     help="'conflict' = main corpus + 5 planted passages that contradict the real papers")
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
    st.markdown("<div class='kicker'>Settings</div>", unsafe_allow_html=True)
    t_answer = st.slider("T_answer: support needed to answer", 0.5, 1.0,
                         float(cfg()["trust_aware"]["t_answer"]), 0.05)
    replay = st.toggle("Replay saved runs (offline)", value=False,
                       help="Show the recorded run for the three demo questions instead of calling the API. "
                            "The app also falls back to these automatically if a live call fails.")
    st.caption(f"Generator / verifier: `{cfg()['models']['generator']}`")
    st.caption(f"Spend so far: \\${total_spend():.2f} of \\${cfg()['budget']['max_usd']:.0f} cap")
    if not has_key("ANTHROPIC_API_KEY"):
        st.error("ANTHROPIC_API_KEY is not set in .env. Turn on replay to show saved runs.")

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="glass hero">
  <div class="kicker">CAP 5602 · Group 8 · Trust Issues</div>
  <h1>Trust-Aware Adaptive RAG</h1>
  <div class="sub">Ask a question about 18 papers on LLM reliability. Every claim in the draft answer is checked
  against the retrieved passages before the system decides what to do.</div>
  <div class="chips">
    <span class="chip">Retrieve</span><span class="arrow">→</span>
    <span class="chip">Generate</span><span class="arrow">→</span>
    <span class="chip">Verify each claim</span><span class="arrow">→</span>
    <span class="chip accent">Decide: answer · retrieve more · flag conflict · abstain</span>
  </div>
</div>""", unsafe_allow_html=True)

st.markdown("<div class='kicker' style='margin:.2rem 0 .4rem'>Try a demo question</div>", unsafe_allow_html=True)
dcols = st.columns(3)
for col, (key, d) in zip(dcols, DEMOS.items()):
    with col:
        st.button(d["label"], key=f"demo_{key}", on_click=load_demo, args=(key,), use_container_width=True)
        st.markdown(f"<div class='note' style='text-align:center;margin-top:-.4rem'>{d['blurb']}</div>",
                    unsafe_allow_html=True)

st.write("")
qcol, mcol = st.columns([3, 1.3])
with qcol:
    question = st.text_input("Ask a question about the papers", key="question",
                             placeholder="e.g. How does Self-RAG decide when to retrieve?")
with mcol:
    mode = st.selectbox("System", MODES, key="mode")
go = st.button("Ask", type="primary", disabled=not question.strip())


# ------------------------------------------------------------------ rendering
def cite_html(text: str) -> str:
    import re
    safe = html.escape(text).replace("\n", "<br>")
    return re.sub(r"\[([A-Z]\d{2}-\d{3})\]", r"<span class='cite'>[\1]</span>", safe)


def pipeline_html(r: Result) -> str:
    """One chip per generate→verify→decide round, so a 3-round abstain stays on one line."""
    rounds, cur = [], {"chunks": 0, "subq": 0}
    for stp in r.trace:
        k = stp.get("step")
        if k == "retrieve":
            cur["chunks"] += len(stp.get("chunk_ids", []))
        elif k == "subquestions":
            cur["subq"] += len(stp.get("subquestions", []))
        elif k == "verify":
            cur["claims"], cur["support"] = stp.get("n_claims", 0), stp.get("support", 0)
        elif k == "decide":
            cur["decision"] = stp.get("decision", "")
            rounds.append(cur)
            cur = {"chunks": 0, "subq": 0}
    if not rounds:  # systems without a decide step
        steps = [s.get("step", "").capitalize() for s in r.trace if s.get("step") in ("retrieve", "generate", "verify")]
        if not steps:
            return ""
        chips = "<span class='arrow'>→</span>".join(f"<div class='step'><b>{html.escape(s)}</b></div>" for s in steps)
        return f"<div class='chips' style='margin-top:1rem'>{chips}</div>"
    chips = []
    for i, rd in enumerate(rounds, 1):
        got = f"{rd['subq']} sub-questions · " if rd["subq"] else ""
        detail = f"{got}{rd['chunks']} chunks · {rd.get('claims', 0)} claims · {rd.get('support', 0):.0%} supported"
        chips.append(f"<div class='step'><b>Round {i} → {html.escape(rd.get('decision', '').replace('_', ' ').lower())}</b>"
                     f"<span>{html.escape(detail)}</span></div>")
    return f"<div class='chips' style='margin-top:1rem'>{'<span class=arrow>→</span>'.join(chips)}</div>"


def snippet(text: str, claim: str, width: int = 420) -> str:
    """The sentence of `text` that overlaps most with `claim`, with a little context, so the
    conflict panel shows the planted sentence instead of the start of the chunk."""
    import re
    sents = re.split(r"(?<=[.!?])\s+", text)
    words = set(re.findall(r"[a-z]{4,}", claim.lower()))
    best = max(range(len(sents)), key=lambda i: len(words & set(re.findall(r"[a-z]{4,}", sents[i].lower()))), default=0)
    out = " ".join(sents[max(0, best - 1): best + 2])
    return (out[:width] + "…") if len(out) > width else out


def render(r: Result, compact: bool = False, replayed: bool = False) -> None:
    color, label = BADGE.get(r.decision, ("#8e98a7", r.decision))
    sup = f"{r.support:.0%}" if r.support is not None else "n/a"
    n_ok = sum(c["verdict"] == "SUPPORTED" for c in r.claims)
    stats_html = "".join(f"<div class='stat'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in [
        ("Support", f"{sup}" + (f" ({n_ok}/{len(r.claims)})" if r.claims else "")),
        ("Rounds", r.rounds), ("Latency", f"{r.latency_s:.1f}s"), ("Cost", f"${r.cost_usd:.4f}"),
        ("Tokens", f"{r.tokens:,}")])
    tag = "<span class='note' style='margin-left:.6rem'>saved run</span>" if replayed else ""
    answer = r.answer or "(no sentences survived verification)"
    if r.conflicts:  # the conflict panel below shows the evidence, so don't repeat it in the answer
        answer = answer.split("Conflicting evidence found:")[0].rstrip()
    body = (f"<div class='glass'><span class='badge' style='background:{color}'>{label}</span>{tag}"
            f"<div class='answer'>{cite_html(answer)}</div>")
    if r.error:
        body += f"<div class='note' style='color:#fb7185'>Error: {html.escape(r.error)}</div>"
    if r.trust_report:
        body += f"<div class='note' style='margin-top:.6rem'>Trust report · {html.escape(r.trust_report)}</div>"
    body += f"<div class='stats'>{stats_html}</div>"
    if not compact:
        body += pipeline_html(r)
    st.markdown(body + "</div>", unsafe_allow_html=True)

    by_id = {h["chunk_id"]: h for h in r.contexts}
    if r.conflicts:
        rows = []
        for c in r.conflicts:
            sides = []
            for side, ids in (("Says", c["supporting"]), ("Contradicted by", c["contradicting"])):
                for cid in ids:
                    h = by_id.get(cid, {})
                    planted = " · planted passage" if cid.startswith("X") else ""
                    sides.append(f"<div class='conflict'><b>{side} [{cid}]</b><span class='note'>{planted}</span><br>"
                                 f"<span class='note'>{html.escape(snippet(h.get('text') or '', c['claim']))}</span></div>")
            rows.append(f"<div style='margin-bottom:.6rem'><b>Claim:</b> {html.escape(c['claim'])}{''.join(sides)}</div>")
        st.markdown(f"<div class='glass'><div class='kicker'>Conflicting evidence</div>{''.join(rows)}</div>",
                    unsafe_allow_html=True)

    if r.claims:
        trs = "".join(
            f"<tr><td>{i}</td><td>{html.escape(c['claim'])}</td>"
            f"<td><span class='vdot' style='background:{VERDICT[c['verdict']][0]}'></span>{VERDICT[c['verdict']][1]}</td>"
            f"<td class='mono'>{', '.join(c['supporting'])}</td><td class='mono'>{', '.join(c['contradicting'])}</td></tr>"
            for i, c in enumerate(r.claims, 1))
        table = (f"<table class='claims'><tr><th>#</th><th>Claim</th><th>Verdict</th><th>Supporting</th>"
                 f"<th>Contradicting</th></tr>{trs}</table>")
        if compact:
            with st.expander(f"Per-claim verdicts ({len(r.claims)})"):
                st.markdown(table, unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='glass'><div class='kicker'>Per-claim verdicts</div>{table}</div>",
                        unsafe_allow_html=True)

    if r.contexts:
        cited = set(r.citations)
        with st.expander(f"Retrieved chunks ({len(r.contexts)}; cited ones marked ★)"):
            for h in r.contexts:
                star = "★ " if h["chunk_id"] in cited else ""
                st.markdown(f"**{star}[{h['chunk_id']}]** {h['title'][:80]} · *{h['section'][:50]}*  "
                            + (f"<span class='note'>similarity {h['score']:.3f}</span>" if h.get("score") else
                               "<span class='note'>added by retrieve-more</span>"), unsafe_allow_html=True)
                st.caption(h["text"][:600] + ("…" if len(h["text"]) > 600 else ""))
    if not compact and r.trace:
        with st.expander("Raw pipeline trace"):
            st.json(r.trace)


def get_result(system: str, q: str) -> tuple[Result, bool]:
    """Live run, or the saved run when replay is on / the live call fails. Returns (result, replayed)."""
    saved = saved_runs().get((system, q.strip()))
    if replay and saved:
        return Result(**saved), True
    r = run(system, q, index=index, t_answer=t_answer)
    if r.error and saved:
        return Result(**saved), True
    return r, False


# ------------------------------------------------------------------ run
if go or st.session_state.autorun:
    st.session_state.autorun = False
    q = question.strip()
    systems = MODE_SYSTEMS[mode]
    if replay and not any((s_, q) in saved_runs() for s_ in systems):
        st.warning("Replay is on, but there is no saved run for this question. Turn replay off to run it live.")
    else:
        with st.spinner("Retrieve → Generate → Verify → Decide …"):
            if len(systems) == 1:
                results = [get_result(systems[0], q)]
            else:
                with ThreadPoolExecutor(max_workers=len(systems)) as ex:
                    results = list(ex.map(lambda s_: get_result(s_, q), systems))
        if any(rep for _, rep in results) and not replay:
            st.info("A live call failed, so this shows the saved run for the same question.")
        if len(systems) == 1:
            render(results[0][0], replayed=results[0][1])
        else:
            cols = st.columns(len(systems))
            for col, sysname, (r, rep) in zip(cols, systems, results):
                with col:
                    st.markdown(f"<div class='kicker'>{LABELS[sysname]}</div>", unsafe_allow_html=True)
                    render(r, compact=len(systems) > 2, replayed=rep)
else:
    st.markdown("<div class='note' style='margin-top:1.5rem'>Pick a demo question above, or type your own. "
                "Trust-Aware runs take about 15–25 seconds.</div>", unsafe_allow_html=True)
