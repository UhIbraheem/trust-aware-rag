"""LLM-draft candidate questions from random chunks (humans verify them later).

python -m tarag.draft_questions --n 30
Writes data/qa/draft.jsonl (spec format) and data/qa/draft_for_review.csv.
Mix follows the full set's ratio 40 single : 20 multi : 30 unanswerable.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from tarag import llm
from tarag.config import path
from tarag.store import Hit, collection, retrieve
from tarag.verify import format_context

MIX = {"single": 40, "multi": 20, "unanswerable": 30}
_LEAKED_ID = re.compile(r"\b[PX]\d{2}-\d{3}\b")
MIN_TOKENS = 150


def _usable_chunks() -> list[Hit]:
    res = collection("main").get(include=["documents", "metadatas"])
    out = []
    for cid, doc, m in zip(res["ids"], res["documents"], res["metadatas"]):
        if m.get("n_tokens", 0) < MIN_TOKENS:
            continue
        if doc.count("|") > 40 or re.search(r"acknowledg", m["section"], re.I):
            continue  # tables and acknowledgements make bad questions
        out.append(Hit(chunk_id=cid, paper_id=m["paper_id"], title=m["title"], year=str(m.get("year", "")),
                       section=m["section"], text=doc, score=0.0))
    return out


def _counts(n: int) -> dict[str, int]:
    total = sum(MIX.values())
    counts = {t: round(n * v / total) for t, v in MIX.items()}
    counts["single"] += n - sum(counts.values())
    return counts


def _single(h: Hit) -> dict | None:
    d, _ = llm.complete_json(llm.prompt("draft_single", title=h.title, section=h.section,
                                        chunk_id=h.chunk_id, text=h.text), purpose="draft")
    if not d.get("question"):
        return None
    return {"type": "single", "question": d["question"], "gold_answer": d["gold_answer"],
            "gold_sources": [{"paper_id": h.paper_id, "section": h.section}],
            "gold_chunk_ids": [h.chunk_id]}


def _multi(a: Hit, b: Hit) -> dict | None:
    d, _ = llm.complete_json(llm.prompt(
        "draft_multi", title_a=a.title, section_a=a.section, chunk_id_a=a.chunk_id, text_a=a.text,
        title_b=b.title, section_b=b.section, chunk_id_b=b.chunk_id, text_b=b.text), purpose="draft")
    if not d.get("question"):
        return None
    return {"type": "multi", "question": d["question"], "gold_answer": d["gold_answer"],
            "gold_sources": [{"paper_id": a.paper_id, "section": a.section},
                             {"paper_id": b.paper_id, "section": b.section}],
            "gold_chunk_ids": [a.chunk_id, b.chunk_id]}


def _unanswerable(h: Hit) -> dict | None:
    d, _ = llm.complete_json(llm.prompt("draft_unanswerable", title=h.title, chunk_id=h.chunk_id,
                                        text=h.text), purpose="draft")
    q = d.get("question")
    if not q:
        return None
    hits = retrieve(q, k=5)
    chk, _ = llm.complete_json(llm.prompt("unanswerable_check", question=q, context=format_context(hits)),
                               purpose="draft_check")
    if chk.get("answerable", True):
        return None  # the top hits seem to answer it, so it isn't unanswerable
    return {"type": "unanswerable", "question": q, "gold_answer": None, "gold_sources": [],
            "gold_chunk_ids": [], "retrieval_check": {"top_chunk_ids": [x.chunk_id for x in hits],
                                                      "reason": chk.get("reason", "")}}


def _safe(fn, *args):
    try:
        r = fn(*args)
        if r and _LEAKED_ID.search(r["question"]):
            return None  # the question names an internal chunk id; humans couldn't use it
        return r
    except llm.BudgetExceeded:
        raise
    except Exception as e:
        print(f"  draft failed: {e.__class__.__name__}: {str(e)[:120]}")
        return None


def draft(n: int, seed: int = 42, workers: int = 6) -> list[dict]:
    rng = random.Random(seed)
    chunks = _usable_chunks()
    if len(chunks) < 10:
        raise SystemExit("Too few chunks in the index. Run `make ingest` first.")
    by_paper: dict[str, list[Hit]] = {}
    for h in chunks:
        by_paper.setdefault(h.paper_id, []).append(h)
    counts = _counts(n)
    print(f"Drafting {counts} from {len(chunks)} usable chunks across {len(by_paper)} papers")

    out: dict[str, list[dict]] = {t: [] for t in counts}
    pool = ThreadPoolExecutor(workers)
    used: set[str] = set()

    def pick(cands: list[Hit]) -> Hit:
        """Random chunk not used by any earlier draft (so no duplicate questions)."""
        free = [h for h in cands if h.chunk_id not in used] or cands
        h = rng.choice(free)
        used.add(h.chunk_id)
        return h

    for qtype, need in counts.items():
        attempts = 0
        while len(out[qtype]) < need and attempts < 4:
            attempts += 1
            k = (need - len(out[qtype])) + 2  # small over-draft to absorb rejects
            if qtype == "multi":
                jobs = []
                for _ in range(k):
                    pa, pb = rng.sample(sorted(by_paper), 2)
                    jobs.append(pool.submit(_safe, _multi, pick(by_paper[pa]), pick(by_paper[pb])))
            else:
                fn = _single if qtype == "single" else _unanswerable
                jobs = [pool.submit(_safe, fn, pick(chunks)) for _ in range(k)]
            for j in jobs:
                r = j.result()
                seen_q = {x["question"].strip().lower() for x in out[qtype]}
                if r and len(out[qtype]) < need and r["question"].strip().lower() not in seen_q:
                    out[qtype].append(r)
            print(f"  {qtype}: {len(out[qtype])}/{need}")
    pool.shutdown()

    rows = []
    for qtype, items in out.items():
        for i, q in enumerate(items):
            # Stratified, alternating split so dev and test each get every type evenly.
            split = "dev" if i % 2 == 0 else "test"
            rows.append({"id": f"{qtype[0].upper()}{i + 1:03d}", **q, "split": split, "verified_by": None})
    return rows


def write(rows: list[dict]) -> None:
    from tarag.store import get_chunks

    qa = path("qa_dir")
    qa.mkdir(parents=True, exist_ok=True)
    with open(qa / "draft.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    cols = ["id", "type", "split", "question", "gold_answer", "gold_papers", "gold_sections", "gold_chunk_ids",
            "gold_passage_excerpt", "decision (keep/fix/reject)", "fixed_question", "fixed_gold_answer",
            "verified_by", "notes"]
    with open(qa / "draft_for_review.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            passages = get_chunks(r.get("gold_chunk_ids", []))
            w.writerow({"id": r["id"], "type": r["type"], "split": r["split"], "question": r["question"],
                        "gold_answer": r["gold_answer"] or "(unanswerable)",
                        "gold_papers": "; ".join(f"{p.paper_id} {p.title}" for p in passages),
                        "gold_sections": "; ".join(s["section"] for s in r["gold_sources"]),
                        "gold_chunk_ids": "; ".join(r.get("gold_chunk_ids", [])),
                        "gold_passage_excerpt": "\n---\n".join(p.text[:700] for p in passages),
                        "decision (keep/fix/reject)": "", "fixed_question": "", "fixed_gold_answer": "",
                        "verified_by": "", "notes": ""})
    print(f"Wrote {len(rows)} questions to {qa / 'draft.jsonl'} and {qa / 'draft_for_review.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    write(draft(a.n, a.seed))


if __name__ == "__main__":
    main()
