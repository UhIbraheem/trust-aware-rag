"""PDF -> Markdown -> chunks -> bge-small embeddings -> Chroma (incremental).

Usage: python -m tarag.ingest
Any PDF in data/raw_pdfs/ that is not already in the index is added; existing
papers are never re-embedded. PDFs not in the manifest (e.g. added by teammates)
get the next free paper_id and a manifest row with source="added".
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import traceback

from tarag.chunking import chunk_paper
from tarag.config import ROOT, cfg, path
from tarag.fetch_papers import MANIFEST_COLS
from tarag.store import collection, embed_passages, passage_text_for_embedding

STATE_FILE = "ingest_state.json"


def _sha1(p) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def _load_manifest() -> list[dict]:
    m = path("manifest")
    if not m.exists():
        return []
    with open(m) as f:
        return list(csv.DictReader(f))


def _save_manifest(rows: list[dict]) -> None:
    with open(path("manifest"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)


def _next_pid(rows: list[dict]) -> str:
    nums = [int(r["paper_id"][1:]) for r in rows if re.fullmatch(r"P\d+", r["paper_id"])]
    return f"P{(max(nums) + 1 if nums else 1):02d}"


def _pdf_title(pdf_path) -> tuple[str, str]:
    import pymupdf
    with pymupdf.open(pdf_path) as doc:
        meta = doc.metadata or {}
    title = (meta.get("title") or "").strip() or pdf_path.stem.replace("_", " ")
    year = (meta.get("creationDate") or "")[2:6]
    return title, year if year.isdigit() else ""


def main() -> int:
    import pymupdf
    import pymupdf4llm

    c = cfg()
    raw, md_dir = path("raw_pdfs"), path("markdown")
    md_dir.mkdir(parents=True, exist_ok=True)
    state_path = path("index") / STATE_FILE
    col = collection("main")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    manifest = _load_manifest()
    by_file = {r["pdf_file"]: r for r in manifest if r.get("pdf_file")}
    pdfs = sorted(raw.glob("*.pdf"))
    new, failures, added_chunks, added_pages = 0, [], 0, 0

    for pdf in pdfs:
        sha = _sha1(pdf)
        if pdf.name in state and state[pdf.name]["sha1"] == sha:
            continue
        row = by_file.get(pdf.name)
        if row is None:
            title, year = _pdf_title(pdf)
            row = {"paper_id": _next_pid(manifest), "title": title, "authors": "", "year": year,
                   "arxiv_id": "", "subtopic": "", "source": "added", "pdf_file": pdf.name}
            manifest.append(row)
            by_file[pdf.name] = row
            _save_manifest(manifest)
        pid = row["paper_id"]
        print(f"[{pid}] {row['title'][:80]}")
        try:
            with pymupdf.open(pdf) as doc:
                pages = doc.page_count
            md = pymupdf4llm.to_markdown(str(pdf), show_progress=False)
            (md_dir / f"{pid}.md").write_text(md)
            chunks = chunk_paper(md, paper_id=pid, title=row["title"], year=row["year"],
                                 size=c["chunking"]["chunk_tokens"],
                                 overlap=c["chunking"]["overlap_tokens"])
            if not chunks:
                raise ValueError("no text extracted (scanned PDF?)")
            # If this file was ingested before with different contents, replace its chunks.
            col.delete(where={"paper_id": pid})
            embs = embed_passages([passage_text_for_embedding(ch.title, ch.section, ch.text) for ch in chunks])
            col.add(ids=[ch.chunk_id for ch in chunks], embeddings=embs,
                    documents=[ch.text for ch in chunks],
                    metadatas=[{"paper_id": ch.paper_id, "title": ch.title, "year": ch.year,
                                "section": ch.section, "n_tokens": ch.n_tokens} for ch in chunks])
            state[pdf.name] = {"sha1": sha, "paper_id": pid, "pages": pages, "chunks": len(chunks)}
            state_path.write_text(json.dumps(state, indent=2))
            new += 1
            added_chunks += len(chunks)
            added_pages += pages
            print(f"    {pages} pages -> {len(chunks)} chunks")
        except Exception as e:
            failures.append((pdf.name, f"{e.__class__.__name__}: {e}"))
            print(f"    FAILED: {e}")
            traceback.print_exc(limit=1, file=sys.stderr)

    total_pages = sum(v["pages"] for v in state.values())
    print("\n=== Ingest summary ===")
    print(f"New papers this run : {new} ({added_pages} pages, {added_chunks} chunks)")
    print(f"Index totals        : {len(state)} papers, {total_pages} pages, {col.count()} chunks")
    print(f"Failures            : {len(failures)}")
    for name, err in failures:
        print(f"  - {name}: {err}")
    (ROOT / "data" / "corpus_stats.json").write_text(json.dumps(
        {"papers": len(state), "pages": total_pages, "chunks": col.count(),
         "failures": [f[0] for f in failures]}, indent=2))
    return 1 if failures and not new else 0


if __name__ == "__main__":
    sys.exit(main())
