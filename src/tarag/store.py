"""Embeddings (bge-small, local) and the persistent Chroma index."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache

from tarag.config import cfg, path

COLLECTION = "chunks"
# bge models recommend this instruction on the query side only.
_lock = threading.RLock()  # embedder + Chroma clients are shared across eval worker threads
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class Hit:
    chunk_id: str
    paper_id: str
    title: str
    year: str
    section: str
    text: str
    score: float  # cosine similarity

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@lru_cache
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(cfg()["embedding"]["model"], device="cpu")


def embedder():
    with _lock:  # first-time construction is not thread-safe
        return _embedder()


def embed_passages(texts: list[str]) -> list[list[float]]:
    return embedder().encode(texts, normalize_embeddings=True, batch_size=32,
                             show_progress_bar=len(texts) > 64).tolist()


def embed_query(q: str) -> list[float]:
    return embedder().encode([QUERY_PREFIX + q], normalize_embeddings=True)[0].tolist()


def passage_text_for_embedding(title: str, section: str, text: str) -> str:
    return f"{title} | {section}\n{text}"


def collection(index: str = "main"):
    with _lock:  # Chroma's PersistentClient must not be constructed concurrently
        return _collection(index)


@lru_cache
def _collection(index: str):
    import chromadb
    from chromadb.config import Settings

    key = "index" if index == "main" else "index_conflict"
    p = path(key)
    p.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(p), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def retrieve(question: str, k: int | None = None, index: str = "main") -> list[Hit]:
    k = k or cfg()["retrieval"]["top_k"]
    with _lock:
        col = collection(index)
        if col.count() == 0:
            raise RuntimeError(f"The '{index}' index is empty. Run `make ingest` first.")
        res = col.query(query_embeddings=[embed_query(question)], n_results=k,
                        include=["documents", "metadatas", "distances"])
    hits = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                                    res["distances"][0]):
        hits.append(Hit(chunk_id=cid, paper_id=meta["paper_id"], title=meta["title"],
                        year=str(meta.get("year", "")), section=meta["section"], text=doc,
                        score=round(1 - dist, 4)))
    return hits


def get_chunks(ids: list[str], index: str = "main") -> list[Hit]:
    if not ids:
        return []
    with _lock:
        res = collection(index).get(ids=ids, include=["documents", "metadatas"])
    by_id = {cid: (doc, meta) for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"])}
    out = []
    for cid in ids:
        if cid in by_id:
            doc, meta = by_id[cid]
            out.append(Hit(chunk_id=cid, paper_id=meta["paper_id"], title=meta["title"],
                           year=str(meta.get("year", "")), section=meta["section"], text=doc, score=0.0))
    return out


def stats(index: str = "main") -> dict:
    col = collection(index)
    n = col.count()
    if n == 0:
        return {"chunks": 0, "papers": 0}
    metas = col.get(include=["metadatas"])["metadatas"]
    papers = {m["paper_id"]: m["title"] for m in metas}
    return {"chunks": n, "papers": len(papers), "paper_titles": papers}
