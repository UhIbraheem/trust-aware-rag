"""Sentence splitting, citation parsing, and the one-call JSON verifier."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from tarag import llm
from tarag.config import cfg

IDK_RAG = "I don't know based on the provided papers."
_IDK_PAT = re.compile(r"\b(i\s+(do\s+not|don['’]t)\s+know)\b", re.IGNORECASE)
_CITE = re.compile(r"\[([A-Za-z0-9_\-:.,;\s]+?)\]")
_CHUNK_ID = re.compile(r"[A-Za-z]+\d+-\d{3}")


class Claim(BaseModel):
    claim: str
    sentence_ids: list[int] = Field(default_factory=list)
    supporting: list[str] = Field(default_factory=list)
    contradicting: list[str] = Field(default_factory=list)
    verdict: Literal["SUPPORTED", "CONTRADICTED", "NOT_FOUND"]

    @field_validator("verdict", mode="before")
    @classmethod
    def _upper(cls, v):
        return str(v).strip().upper().replace(" ", "_")


class Verification(BaseModel):
    claims: list[Claim]


def is_idk(text: str) -> bool:
    return bool(_IDK_PAT.search(text or "")) and len(text) < 400


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences; a trailing citation like '[P01-002]' stays with its sentence."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])(?:\s*(\[[^\]]+\]))?\s+(?=[A-Z0-9\"(])", text)
    # re.split with a group interleaves captured citations; glue them back on.
    out, i = [], 0
    while i < len(parts):
        s = parts[i] or ""
        if i + 1 < len(parts) and parts[i + 1]:
            s = s + " " + parts[i + 1]
        if s.strip():
            out.append(s.strip())
        i += 2
    return out


def citations(sentence: str) -> list[str]:
    ids = []
    for group in _CITE.findall(sentence):
        ids.extend(_CHUNK_ID.findall(group))
    return list(dict.fromkeys(ids))


def number_sentences(sentences: list[str]) -> str:
    return "\n".join(f"[S{i}] {s}" for i, s in enumerate(sentences, 1))


def format_context(hits) -> str:
    return "\n\n".join(f"[{h.chunk_id}] ({h.title}; section: {h.section})\n{h.text}" for h in hits)


def parse_verification(data: dict) -> Verification:
    return Verification.model_validate(data)


def verify(question: str, answer: str, hits) -> tuple[Verification, list[llm.Call]]:
    """One JSON-mode LLM call per answer (plus at most one retry if parsing fails)."""
    sentences = split_sentences(answer)
    if not sentences or is_idk(answer):
        return Verification(claims=[]), []
    text = llm.prompt("verify", question=question, numbered_answer=number_sentences(sentences),
                      context=format_context(hits))
    data, calls = llm.complete_json(text, model=cfg()["models"]["verifier"], purpose="verify",
                                    validate=parse_verification, max_tokens=2048)
    # Keep only chunk ids that were actually in the context.
    valid = {h.chunk_id for h in hits}
    for c in data.claims:
        c.supporting = [x for x in c.supporting if x in valid]
        c.contradicting = [x for x in c.contradicting if x in valid]
        if c.verdict == "SUPPORTED" and not c.supporting:
            c.verdict = "NOT_FOUND"
    return data, calls


def drop_sentences(answer: str, claims: list[Claim], drop_verdicts: set[str]) -> str:
    """Remove every sentence that carries at least one claim whose verdict is in drop_verdicts."""
    sentences = split_sentences(answer)
    bad = {sid for c in claims if c.verdict in drop_verdicts for sid in c.sentence_ids}
    kept = [s for i, s in enumerate(sentences, 1) if i not in bad]
    return " ".join(kept)
