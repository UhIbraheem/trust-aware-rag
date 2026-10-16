from tarag.chunking import chunk_paper, n_tokens, split_sections, strip_references, window

BODY = " ".join(f"word{i}" for i in range(400))
MD = f"""# A Fixture Title

## 1 Introduction
{BODY}

## 2 Method
{BODY} {BODY}

## References
[1] Someone. Some reference. 2020.
[2] Someone else. Another reference. 2021.
"""


def test_strip_references_removes_bibliography():
    out = strip_references(MD)
    assert "Some reference" not in out
    assert "## 2 Method" in out


def test_strip_references_keeps_text_without_heading():
    md = "## Intro\n" + BODY
    assert strip_references(md) == md


def test_references_mention_early_is_not_cut():
    md = "## Contents\nReferences\n" + ("## Body\n" + BODY + "\n") * 5
    assert "## Body" in strip_references(md)


def test_split_sections_uses_headings():
    titles = [t for t, _ in split_sections(strip_references(MD))]
    assert "1 Introduction" in titles and "2 Method" in titles


def test_window_size_and_overlap():
    text = " ".join(f"tok{i}" for i in range(3000))
    pieces = window(text, 500, 80)
    assert len(pieces) > 1
    assert all(n_tokens(p) <= 500 for p in pieces)
    # Neighbouring windows share their boundary text.
    tail = pieces[0].split()[-5:]
    assert " ".join(tail) in pieces[1]


def test_short_text_is_one_window():
    assert window("just a few words", 500, 80) == ["just a few words"]


def test_chunk_paper_ids_and_metadata():
    chunks = chunk_paper(MD, paper_id="P07", title="A Fixture Title", year="2025", size=500, overlap=80)
    assert chunks, "expected chunks"
    assert [c.chunk_id for c in chunks] == [f"P07-{i:03d}" for i in range(len(chunks))]
    assert all(c.paper_id == "P07" and c.year == "2025" for c in chunks)
    assert all(c.n_tokens <= 500 for c in chunks)
    assert not any("Some reference" in c.text for c in chunks)
    assert {c.section for c in chunks} >= {"1 Introduction", "2 Method"}


def test_strip_references_bold_heading():
    md = ("## Intro\n" + BODY + "\n") * 3 + "## **References** \n[1] A reference.\n"
    assert "A reference" not in strip_references(md)
