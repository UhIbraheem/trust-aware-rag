"""Download the seed corpus from arXiv (see context/claude_code/seed_papers.md).

Usage: python -m tarag.fetch_papers
Writes PDFs to data/raw_pdfs/, data/corpus_manifest.csv, and data/MISSING.md.
Sleeps 3 s between arXiv calls (arXiv API etiquette).
"""
from __future__ import annotations

import csv
import difflib
import html
import re
import time
import xml.etree.ElementTree as ET

import requests

from tarag.config import ROOT, path

API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
HEADERS = {"User-Agent": "tarag-class-project/0.1 (CAP5602 FIU; research prototype)"}
SLEEP_S = 3.0
DATE_RANGE = "submittedDate:[202401010000 TO 202612312359]"

# (title, known arXiv id or None, subtopic)
SEEDS = [
    ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "2005.11401", "rag_methods"),
    ("Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", "2310.11511", "rag_methods"),
    ("Corrective Retrieval Augmented Generation", "2401.15884", "rag_methods"),
    ("RAGAs: Automated Evaluation of Retrieval Augmented Generation", "2309.15217", "evaluation"),
    ("Boosting the Potential of Large Language Models with an Intelligent Information Assistant", "2411.06805", "retrieval_agentic"),
    ("RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation", None, "evaluation"),
    ("SeaKR: Self-aware Knowledge Retrieval for Adaptive Retrieval Augmented Generation", None, "retrieval_agentic"),
    ("Adaptive Retrieval Without Self-Knowledge? Bringing Uncertainty Back Home", None, "retrieval_agentic"),
    ("Correctness is not Faithfulness in RAG Attributions", None, "evaluation"),
    ("A Survey of RAG-Reasoning Systems in Large Language Models", "2507.09477", "retrieval_agentic"),
    ("Generate but Verify: Answering with Faithfulness in RAG-based Question Answering", None, "hallucination"),
    ("SCMRAG: Self-Corrective Multihop Retrieval Augmented Generation System for LLM Agents", None, "retrieval_agentic"),
]

# (search phrase, subtopic); top 2 new results from each
TOPUPS = [
    ("retrieval augmented generation hallucination", "hallucination"),
    ("evidence sufficiency abstention RAG", "hallucination"),
    ("RAG faithfulness evaluation", "evaluation"),
    ("agentic retrieval augmented generation", "retrieval_agentic"),
]

MANIFEST_COLS = ["paper_id", "title", "authors", "year", "arxiv_id", "subtopic", "source", "pdf_file"]

_last_call = 0.0


def _get(url: str, tries: int = 5, timeout: int = 60, **kw) -> requests.Response:
    global _last_call
    for attempt in range(tries):
        wait = SLEEP_S - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        backoff = SLEEP_S * (attempt + 2)
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout, **kw)
            _last_call = time.time()
            if r.status_code == 200:
                return r
            if r.status_code == 429:
                backoff = max(backoff, float(r.headers.get("Retry-After", 0) or 0), 15 * (attempt + 1))
            print(f"  HTTP {r.status_code} for {url}; retrying in {backoff:.0f}s")
        except requests.RequestException as e:
            _last_call = time.time()
            print(f"  network error ({e.__class__.__name__}) for {url}; retrying in {backoff:.0f}s")
        if attempt < tries - 1:
            time.sleep(backoff)
    raise RuntimeError(f"failed to fetch {url}")


# The export.arxiv.org API sometimes stops answering (rate limiting). When it does we
# switch to the arxiv.org abs pages (citation_* meta tags) and the arxiv.org search UI.
_api_ok = True


def _api(params: dict) -> str | None:
    global _api_ok
    if not _api_ok:
        return None
    try:
        return _get(API, tries=2, timeout=20, params=params).text
    except RuntimeError:
        print("  arXiv API not responding; falling back to arxiv.org HTML pages for the rest of the run")
        _api_ok = False
        return None


def _strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def _abs_meta(arxiv_id: str) -> dict | None:
    t = _get(f"https://arxiv.org/abs/{arxiv_id}").text
    def metas(name):
        return [html.unescape(v) for v in re.findall(rf'<meta name="{name}" content="([^"]*)"', t)]
    title = metas("citation_title")
    if not title:
        return None
    date = (metas("citation_date") or [""])[0]
    return {"arxiv_id": arxiv_id, "title": re.sub(r"\s+", " ", title[0]).strip(),
            "authors": "; ".join(metas("citation_author")), "year": date[:4]}


def _html_search(params: dict, advanced: bool = False) -> list[dict]:
    url = "https://arxiv.org/search/advanced" if advanced else "https://arxiv.org/search/"
    t = _get(url, params=params).text
    out = []
    for block in t.split('<li class="arxiv-result">')[1:]:
        m = re.search(r'arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5})', block)
        tm = re.search(r'<p class="title is-5 mathjax">(.*?)</p>', block, re.S)
        am = re.search(r'<span class="abstract-full[^>]*>(.*?)</span>\s*</p>', block, re.S)
        if m and tm:
            out.append({"arxiv_id": m.group(1), "title": _strip_tags(tm.group(1)), "authors": "", "year": "",
                        "abstract": _strip_tags(am.group(1)).replace("△ Less", "").strip() if am else ""})
    return out


def _norm(s: str) -> str:
    """Lowercase, punctuation -> space, collapse whitespace ("Self-aware" -> "self aware")."""
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", " ", s.lower())).strip()
    return re.sub(r"\blarge language models\b", "llms", s)


def titles_match(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    # Spelling-level differences only: same word count and very similar characters.
    if len(na.split()) == len(nb.split()) and difflib.SequenceMatcher(None, na, nb).ratio() >= 0.92:
        return True
    # "Towards X: A Survey of Y" matches seed "A Survey of Y" (the seed is the whole subtitle).
    return any(":" in t and _norm(t.split(":", 1)[1]) == _norm(o) for t, o in ((a, b), (b, a)))


def _parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", ATOM):
        id_url = e.findtext("a:id", "", ATOM)
        m = re.search(r"abs/([^v]+)(v\d+)?$", id_url)
        if not m:
            continue
        out.append({
            "arxiv_id": m.group(1),
            "title": re.sub(r"\s+", " ", e.findtext("a:title", "", ATOM)).strip(),
            "authors": "; ".join(a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)),
            "year": e.findtext("a:published", "", ATOM)[:4],
        })
    return out


def by_id(arxiv_id: str) -> dict | None:
    x = _api({"id_list": arxiv_id})
    if x is not None:
        hits = _parse(x)
        return hits[0] if hits else None
    return _abs_meta(arxiv_id)


def by_title(title: str) -> dict | None:
    words = [w for w in _norm(title).split() if len(w) > 1]
    x = _api({"search_query": "ti:\"" + " ".join(words) + "\"", "max_results": 5})
    hits = _parse(x) if x is not None else _html_search(
        {"query": " ".join(words), "searchtype": "title", "size": 25})
    for h in hits:
        if titles_match(h["title"], title):
            return h if h["year"] else (_abs_meta(h["arxiv_id"]) or h)
    return None


def topup_search(phrase: str, n: int = 10) -> list[dict]:
    """Relevance-ranked search restricted to papers submitted 2024-2026."""
    words = [w for w in _norm(phrase).split() if w]
    x = _api({"search_query": " AND ".join(f"all:{w}" for w in words) + f" AND {DATE_RANGE}",
              "max_results": n, "sortBy": "relevance"})
    if x is not None:
        return _parse(x)
    # arxiv.org's search UI only sorts by date, so rank 50 candidates by embedding similarity
    # of title+abstract to the phrase (bge-small, the same model as the index).
    hits = _html_search({"advanced": "", "terms-0-operator": "AND", "terms-0-term": phrase,
                         "terms-0-field": "all", "classification-include_cross_list": "include",
                         "date-filter_by": "date_range", "date-from_date": "2024-01-01",
                         "date-to_date": "2026-12-31", "date-date_type": "submitted_date",
                         "abstracts": "show", "size": 50, "order": ""}, advanced=True)
    if not hits:
        return []
    from tarag.store import embed_passages, embed_query
    q = embed_query(phrase)
    docs = embed_passages([f"{h['title']}\n{h.get('abstract', '')}" for h in hits])
    scored = sorted(zip(hits, docs), key=lambda hd: -sum(a * b for a, b in zip(q, hd[1])))
    return [h for h, _ in scored][:n]


def download_pdf(arxiv_id: str, dest) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    # Reuse a copy from an earlier run that was saved under a different paper id.
    for old in dest.parent.glob(f"P*_{arxiv_id.replace('/', '_')}.pdf"):
        if old.stat().st_size > 10_000:
            old.rename(dest)
            return True
    r = _get(f"https://arxiv.org/pdf/{arxiv_id}")
    if not r.content.startswith(b"%PDF"):
        return False
    dest.write_bytes(r.content)
    return True


def main() -> None:
    global _api_ok
    import os
    if os.environ.get("ARXIV_HTML_ONLY"):
        _api_ok = False  # skip straight to the arxiv.org pages when the API is known to be down
    raw = path("raw_pdfs")
    raw.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    missing: list[str] = []
    seen: set[str] = set()

    def add(meta: dict, subtopic: str) -> None:
        pid = f"P{len(rows) + 1:02d}"
        fname = f"{pid}_{meta['arxiv_id'].replace('/', '_')}.pdf"
        print(f"  [{pid}] {meta['arxiv_id']}  {meta['title'][:80]}")
        if not download_pdf(meta["arxiv_id"], raw / fname):
            missing.append(f"- {meta['title']} ({meta['arxiv_id']}): PDF download failed")
            return
        seen.add(meta["arxiv_id"])
        rows.append({"paper_id": pid, "title": meta["title"], "authors": meta["authors"],
                     "year": meta["year"], "arxiv_id": meta["arxiv_id"], "subtopic": subtopic,
                     "source": "seed", "pdf_file": fname})

    print("Seed papers:")
    for title, known, subtopic in SEEDS:
        meta = by_id(known) if known else by_title(title)
        if meta and not titles_match(meta["title"], title):
            print(f"  ! title mismatch for {known}: got '{meta['title']}'")
            meta = by_title(title)
        if not meta:
            print(f"  - not found on arXiv: {title}")
            missing.append(f"- {title}: no arXiv entry with a matching title")
            continue
        add(meta, subtopic)

    print("Top-up searches (2024-2026):")
    for phrase, subtopic in TOPUPS:
        taken = 0
        for h in topup_search(phrase):
            if taken == 2:
                break
            if h["arxiv_id"] in seen or any(titles_match(h["title"], t) for t, _, _ in SEEDS):
                continue
            if not h["year"]:
                h = _abs_meta(h["arxiv_id"]) or h
            add(h, subtopic)
            taken += 1

    with open(path("manifest"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)
    (ROOT / "data" / "MISSING.md").write_text(
        "# Seed papers not fetched\n\n" + ("\n".join(missing) if missing else "None.") + "\n")
    print(f"\nDone: {len(rows)} PDFs in {raw}, {len(missing)} missing (see data/MISSING.md).")


if __name__ == "__main__":
    main()
