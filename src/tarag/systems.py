"""The four systems compared in the study. All return the same Result shape.

direct       : LLM only, no retrieval
rag          : retrieve top-5 -> generate with citations (may say "I don't know")
rag_verify   : rag -> verify -> delete sentences whose claims are NOT_FOUND
trust_aware  : retrieve -> generate -> verify -> decide, with up to 2 retrieve-more rounds
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from tarag import llm
from tarag.config import cfg
from tarag.decide import ABSTAIN, ANSWER, FLAG_CONFLICT, RETRIEVE_MORE, decide, support_ratio
from tarag.store import Hit, retrieve
from tarag.verify import (citations, drop_sentences, format_context, is_idk, split_sentences,
                          verify)

SYSTEMS = ["direct", "rag", "rag_verify", "trust_aware"]
LABELS = {"direct": "Direct LLM", "rag": "Conventional RAG", "rag_verify": "RAG + Verification",
          "trust_aware": "Trust-Aware RAG"}
MAX_SUBQUESTIONS = 4


@dataclass
class Result:
    system: str
    question: str
    answer: str
    decision: str                      # ANSWER | ABSTAIN | FLAG_CONFLICT
    claims: list[dict] = field(default_factory=list)      # verifier output (claim, verdict, supporting, contradicting)
    citations: list[str] = field(default_factory=list)    # chunk_ids cited in the final answer
    rounds: int = 1                    # generate->verify passes (1 + retrieve-more rounds)
    tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    trace: list[dict] = field(default_factory=list)
    support: float | None = None       # share of SUPPORTED claims (verifying systems only)
    contexts: list[dict] = field(default_factory=list)    # every chunk shown to the generator
    trust_report: str = ""
    conflicts: list[dict] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class _Run:
    """Accumulates calls and trace steps for one question."""

    def __init__(self, system: str, question: str):
        self.system, self.question = system, question
        self.calls: list[llm.Call] = []
        self.trace: list[dict] = []
        self.t0 = time.time()

    def call(self, text: str, purpose: str) -> str:
        c = llm.complete(text, purpose=purpose)
        self.calls.append(c)
        return c.text.strip()

    def step(self, **kw) -> None:
        self.trace.append(kw)

    def finish(self, **kw) -> Result:
        answer = kw.get("answer", "")
        cites = [cid for s in split_sentences(answer) for cid in citations(s)]
        return Result(system=self.system, question=self.question,
                      citations=list(dict.fromkeys(cites)),
                      tokens=sum(c.tokens_in + c.tokens_out for c in self.calls),
                      cost_usd=round(sum(c.cost_usd for c in self.calls), 6),
                      latency_s=round(time.time() - self.t0, 3), trace=self.trace, **kw)


def _generate(run: _Run, hits: list[Hit]) -> str:
    text = llm.prompt("generate", question=run.question, context=format_context(hits))
    ans = run.call(text, "generate")
    run.step(step="generate", n_context=len(hits), answer=ans)
    return ans


def _retrieve(run: _Run, query: str, index: str, k: int | None = None) -> list[Hit]:
    hits = retrieve(query, k=k, index=index)
    run.step(step="retrieve", query=query, chunk_ids=[h.chunk_id for h in hits],
             scores=[h.score for h in hits])
    return hits


def _verify(run: _Run, answer: str, hits: list[Hit]):
    v, calls = verify(run.question, answer, hits)
    run.calls.extend(calls)
    claims = v.claims
    run.step(step="verify", n_claims=len(claims), support=round(support_ratio(claims), 3),
             verdicts=[c.verdict for c in claims], retries=max(0, len(calls) - 1))
    return claims


def run_direct(question: str, index: str = "main", **_) -> Result:
    run = _Run("direct", question)
    ans = run.call(llm.prompt("direct", question=question), "generate")
    run.step(step="generate", n_context=0, answer=ans)
    return run.finish(answer=ans, decision=ABSTAIN if is_idk(ans) else ANSWER)


def run_rag(question: str, index: str = "main", **_) -> Result:
    run = _Run("rag", question)
    hits = _retrieve(run, question, index)
    ans = _generate(run, hits)
    return run.finish(answer=ans, decision=ABSTAIN if is_idk(ans) else ANSWER,
                      contexts=[h.as_dict() for h in hits])


def run_rag_verify(question: str, index: str = "main", **_) -> Result:
    run = _Run("rag_verify", question)
    hits = _retrieve(run, question, index)
    draft = _generate(run, hits)
    if is_idk(draft):  # the generator itself declined; the verify stage never abstains
        return run.finish(answer=draft, decision=ABSTAIN, contexts=[h.as_dict() for h in hits])
    claims = _verify(run, draft, hits)
    final = drop_sentences(draft, claims, {"NOT_FOUND"})
    run.step(step="filter", dropped=len(split_sentences(draft)) - len(split_sentences(final)))
    return run.finish(answer=final, decision=ANSWER, claims=[c.model_dump() for c in claims],
                      support=round(support_ratio(claims), 3), contexts=[h.as_dict() for h in hits])


def _subquestions(run: _Run, claims) -> list[str]:
    unsupported = [c.claim for c in claims if c.verdict != "SUPPORTED"][:MAX_SUBQUESTIONS]
    text = llm.prompt("subquestions", question=run.question,
                      claims="\n".join(f"- {c}" for c in unsupported) or "(none)", n_default=2)
    data, calls = llm.complete_json(text, purpose="subquestions",
                                    validate=lambda d: [str(q) for q in d["subquestions"]][:MAX_SUBQUESTIONS])
    run.calls.extend(calls)
    run.step(step="subquestions", subquestions=data)
    return data or [run.question]


def _conflict_answer(draft: str, claims, hits: dict[str, Hit]) -> tuple[str, list[dict]]:
    conflicts = []
    lines = [draft, "", "Conflicting evidence found:"]
    for c in claims:
        if not (c.supporting and c.contradicting):
            continue
        conflicts.append({"claim": c.claim, "supporting": c.supporting, "contradicting": c.contradicting})
        lines.append(f"- Claim: {c.claim}")
        for label, ids in (("Supported by", c.supporting), ("Contradicted by", c.contradicting)):
            for cid in ids:
                snippet = hits[cid].text[:220].replace("\n", " ") if cid in hits else ""
                lines.append(f"  - {label} [{cid}]: \"{snippet}...\"")
    return "\n".join(lines), conflicts


def run_trust_aware(question: str, index: str = "main", t_answer: float | None = None, **_) -> Result:
    c = cfg()["trust_aware"]
    t_answer = c["t_answer"] if t_answer is None else t_answer
    max_extra = c["max_extra_rounds"]
    run = _Run("trust_aware", question)
    hits = _retrieve(run, question, index)
    rounds_used = 0
    while True:
        draft = _generate(run, hits)
        claims = _verify(run, draft, hits)
        decision = decide(claims, rounds_used, t_answer, max_extra)
        sup = support_ratio(claims)
        run.step(step="decide", decision=decision, support=round(sup, 3), t_answer=t_answer,
                 rounds_used=rounds_used)
        if decision != RETRIEVE_MORE:
            break
        rounds_used += 1
        seen = {h.chunk_id for h in hits}
        for q in _subquestions(run, claims):
            for h in _retrieve(run, q, index, k=cfg()["retrieval"]["subq_top_k"]):
                if h.chunk_id not in seen:
                    hits.append(h)
                    seen.add(h.chunk_id)

    by_id = {h.chunk_id: h for h in hits}
    common = dict(claims=[x.model_dump() for x in claims], rounds=rounds_used + 1,
                  support=round(sup, 3), contexts=[h.as_dict() for h in hits])
    n_sup = sum(x.verdict == "SUPPORTED" for x in claims)
    if decision == FLAG_CONFLICT:
        answer, conflicts = _conflict_answer(draft, claims, by_id)
        return run.finish(answer=answer, decision=FLAG_CONFLICT, conflicts=conflicts,
                          trust_report=f"Conflict on {len(conflicts)} claim(s); support {sup:.0%}; "
                                       f"rounds {rounds_used + 1}", **common)
    if decision == ANSWER:
        final = drop_sentences(draft, claims, {"NOT_FOUND", "CONTRADICTED"})
        papers = sorted({by_id[cid].paper_id for x in claims if x.verdict == "SUPPORTED"
                         for cid in x.supporting if cid in by_id})
        report = (f"Support {sup:.0%} ({n_sup}/{len(claims)} claims) | sources: "
                  f"{', '.join(papers) or 'none'} | rounds: {rounds_used + 1}")
        return run.finish(answer=final, decision=ANSWER, trust_report=report, **common)
    missing = [x.claim for x in claims if x.verdict != "SUPPORTED"]
    searched = list(dict.fromkeys(q for st in run.trace if st["step"] == "subquestions" for q in st["subquestions"]))
    answer = "The papers I have don't support an answer."
    if missing:
        answer += " Missing support for: " + "; ".join(missing[:5]) + "."
    else:
        answer += " None of the retrieved passages addressed the question."
    if searched:
        answer += " Also searched for: " + "; ".join(searched[:6]) + "."
    return run.finish(answer=answer, decision=ABSTAIN,
                      trust_report=f"Abstained after {rounds_used + 1} rounds; best support {sup:.0%}",
                      **common)


RUNNERS = {"direct": run_direct, "rag": run_rag, "rag_verify": run_rag_verify,
           "trust_aware": run_trust_aware}


def run(system: str, question: str, index: str = "main", t_answer: float | None = None) -> Result:
    if system not in RUNNERS:
        raise ValueError(f"unknown system {system!r}; choose from {SYSTEMS}")
    try:
        return RUNNERS[system](question, index=index, t_answer=t_answer)
    except llm.BudgetExceeded:
        raise
    except Exception as e:  # keep batch runs going; the error is recorded on the Result
        return Result(system=system, question=question, answer="", decision="ERROR",
                      error=f"{e.__class__.__name__}: {e}")
