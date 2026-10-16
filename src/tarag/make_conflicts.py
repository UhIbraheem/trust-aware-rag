"""Build the planted-conflict index.

python -m tarag.make_conflicts --n 5
Takes N drafted single-paper questions, asks the LLM to write an edited copy of each
gold chunk that contradicts a key fact, and builds data/index_conflict/ = a full copy
of the main index + the edited chunks. The main index is never modified.
Conflict questions are appended to data/qa/draft.jsonl with type="conflict".
"""
from __future__ import annotations

import argparse
import json
import random

from tarag import llm
from tarag.config import path
from tarag.draft_questions import write as write_qa
from tarag.store import COLLECTION, embed_passages, get_chunks, passage_text_for_embedding


def _conflict_collection(fresh: bool):
    import chromadb
    from chromadb.config import Settings

    p = path("index_conflict")
    p.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(p), settings=Settings(anonymized_telemetry=False))
    if fresh:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def _copy_main(dst) -> int:
    from tarag.store import collection
    src = collection("main")
    n, offset, batch = src.count(), 0, 500
    while offset < n:
        part = src.get(include=["embeddings", "documents", "metadatas"], limit=batch, offset=offset)
        dst.add(ids=part["ids"], embeddings=part["embeddings"], documents=part["documents"],
                metadatas=part["metadatas"])
        offset += batch
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    qa_file = path("qa_dir") / "draft.jsonl"
    rows = [json.loads(line) for line in qa_file.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["type"] != "conflict"]  # rebuild conflicts from scratch
    singles = [r for r in rows if r["type"] == "single" and r.get("gold_chunk_ids")]
    if len(singles) < a.n:
        raise SystemExit(f"Need {a.n} single-paper questions, found {len(singles)}. Run draft_questions first.")
    chosen = random.Random(a.seed).sample(singles, a.n)

    dst = _conflict_collection(fresh=True)
    copied = _copy_main(dst)
    print(f"Copied {copied} chunks from the main index into data/index_conflict/")

    conflicts = []
    for i, q in enumerate(chosen, 1):
        gold = get_chunks(q["gold_chunk_ids"][:1])[0]
        d, _ = llm.complete_json(llm.prompt("conflict_edit", question=q["question"],
                                            gold_answer=q["gold_answer"], text=gold.text),
                                 purpose="conflict", max_tokens=2048)
        pid = f"X{i:02d}"
        cid = f"{pid}-000"
        edited = d["edited_passage"]
        dst.add(ids=[cid], embeddings=embed_passages([passage_text_for_embedding(gold.title, gold.section, edited)]),
                documents=[edited],
                metadatas=[{"paper_id": pid, "title": gold.title, "year": gold.year, "section": gold.section,
                            "n_tokens": 0, "planted": True, "edited_from": gold.chunk_id}])
        conflicts.append({"id": f"K{i:03d}", "type": "conflict", "question": q["question"],
                          "gold_answer": q["gold_answer"], "gold_sources": q["gold_sources"],
                          "gold_chunk_ids": q["gold_chunk_ids"], "planted_chunk_id": cid,
                          "contradicting_answer": d.get("contradicting_answer"), "source_question": q["id"],
                          "split": "dev" if i % 2 == 1 else "test", "verified_by": None})
        print(f"  [{cid}] edited {gold.chunk_id} for {q['id']}: {d.get('contradicting_answer', '')[:90]}")

    write_qa(rows + conflicts)
    (path("qa_dir") / "conflicts.jsonl").write_text("".join(json.dumps(c) + "\n" for c in conflicts))
    print(f"Conflict index ready ({dst.count()} chunks). Use --index conflict.")


if __name__ == "__main__":
    main()
