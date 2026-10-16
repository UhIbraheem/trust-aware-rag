"""Markdown cleanup, References stripping, and section-aware token chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

_REF_HEADING = re.compile(
    r"^\s*(#{1,6}\s*|\*\*\s*)?(\d+(\.\d+)*\.?\s*)?(references|bibliography|reference list)\s*(\*\*)?\s*$",
    re.IGNORECASE)
_HEADING = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_BOLD_HEADING = re.compile(r"^\s*\*\*(\d+(\.\d+)*\.?\s+[A-Z][^*]{1,80})\*\*\s*$")
MIN_SECTION_TOKENS = 40


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    title: str
    year: str
    section: str
    text: str
    n_tokens: int


@lru_cache
def _enc():
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(_enc().encode(text))


def strip_references(md: str) -> str:
    """Drop everything from the last References/Bibliography heading onward.

    The *last* match is used so a 'References' mention in a table of contents
    does not cut the paper. Appendices that follow the references are dropped too.
    """
    lines = md.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if _REF_HEADING.match(line):
            idx = i
    if idx is None or idx < len(lines) * 0.3:  # a match in the first 30% is almost surely not the bibliography
        return md
    return "\n".join(lines[:idx]).rstrip() + "\n"


def _heading(line: str) -> str | None:
    m = _HEADING.match(line) or _BOLD_HEADING.match(line)
    if not m:
        return None
    h = re.sub(r"[*_`]", "", m.group(1)).strip()
    return h or None


def split_sections(md: str) -> list[tuple[str, str]]:
    """Return [(section_title, body)] using Markdown headings. Tiny sections merge forward."""
    sections: list[tuple[str, list[str]]] = [("Front matter", [])]
    for line in md.splitlines():
        h = _heading(line)
        if h:
            sections.append((h, []))
        else:
            sections[-1][1].append(line)
    out: list[tuple[str, str]] = []
    carry_title, carry = None, ""
    for title, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if carry:
            body = (carry + "\n\n" + body).strip()
            title = carry_title or title
            carry_title, carry = None, ""
        if not body:
            continue
        if n_tokens(body) < MIN_SECTION_TOKENS:
            carry_title, carry = title, body
            continue
        out.append((title, body))
    if carry:
        if out:
            out[-1] = (out[-1][0], out[-1][1] + "\n\n" + carry)
        else:
            out.append((carry_title or "Body", carry))
    return out


def window(text: str, size: int, overlap: int) -> list[str]:
    """Split text into token windows of `size` with `overlap` tokens shared between neighbours."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    toks = _enc().encode(text)
    if len(toks) <= size:
        return [text]
    step = size - overlap
    pieces = []
    for start in range(0, len(toks), step):
        piece = toks[start:start + size]
        pieces.append(_enc().decode(piece))
        if start + size >= len(toks):
            break
    return pieces


def clean_markdown(md: str) -> str:
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = re.sub(r"[ \t]+\n", "\n", md)
    return md


def chunk_paper(md: str, *, paper_id: str, title: str, year: str,
                size: int = 500, overlap: int = 80) -> list[Chunk]:
    md = strip_references(clean_markdown(md))
    chunks: list[Chunk] = []
    for section, body in split_sections(md):
        for piece in window(body, size, overlap):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(Chunk(chunk_id=f"{paper_id}-{len(chunks):03d}", paper_id=paper_id,
                                title=title, year=str(year), section=section[:120],
                                text=piece, n_tokens=n_tokens(piece)))
    return chunks
