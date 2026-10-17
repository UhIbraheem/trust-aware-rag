import pytest
from pydantic import ValidationError

from tarag import llm, verify
from tarag.llm import Call, extract_json


def test_extract_json_plain_and_fenced():
    assert extract_json('{"claims": []}') == {"claims": []}
    assert extract_json('```json\n{"claims": []}\n```') == {"claims": []}
    assert extract_json('Sure! Here it is: {"a": 1} hope that helps') == {"a": 1}


def test_extract_json_rejects_non_json():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_parse_verification_valid_and_normalises_verdict():
    v = verify.parse_verification({"claims": [
        {"claim": "x", "sentence_ids": [1], "supporting": ["P01-000"], "contradicting": [], "verdict": "supported"},
        {"claim": "y", "verdict": "not found"}]})
    assert [c.verdict for c in v.claims] == ["SUPPORTED", "NOT_FOUND"]
    assert v.claims[1].supporting == []


def test_parse_verification_rejects_bad_verdict():
    with pytest.raises(ValidationError):
        verify.parse_verification({"claims": [{"claim": "x", "verdict": "MAYBE"}]})


def _fake(replies):
    it = iter(replies)
    def fake_complete(text, **kw):
        return Call(model="fake", purpose=kw.get("purpose", ""), tokens_in=10, tokens_out=5,
                    cost_usd=0.0, latency_s=0.0, text=next(it))
    return fake_complete


def test_complete_json_retries_once(monkeypatch):
    monkeypatch.setattr(llm, "complete", _fake(["not json", '{"claims": []}']))
    data, calls = llm.complete_json("prompt", validate=verify.parse_verification)
    assert data.claims == [] and len(calls) == 2


def test_complete_json_gives_up_after_retry(monkeypatch):
    monkeypatch.setattr(llm, "complete", _fake(["bad", "still bad"]))
    with pytest.raises(ValueError):
        llm.complete_json("prompt")


def test_verify_drops_unknown_chunk_ids(monkeypatch, hits):
    reply = ('{"claims": [{"claim": "The sorter uses three bins.", "sentence_ids": [1], '
             '"supporting": ["P01-000", "P99-999"], "contradicting": ["P02-004"], "verdict": "SUPPORTED"}, '
             '{"claim": "Made up.", "sentence_ids": [2], "supporting": ["P99-999"], "contradicting": [], '
             '"verdict": "SUPPORTED"}]}')
    monkeypatch.setattr(llm, "complete", _fake([reply]))
    v, _ = verify.verify("q", "The sorter uses three bins [P01-000]. Made up [P99-999].", hits)
    assert v.claims[0].supporting == ["P01-000"] and v.claims[0].contradicting == ["P02-004"]
    # A SUPPORTED claim whose only support was an unknown id becomes NOT_FOUND.
    assert v.claims[1].verdict == "NOT_FOUND"


def test_verify_skips_idk_answers(monkeypatch, hits):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: pytest.fail("should not call the LLM"))
    v, calls = verify.verify("q", verify.IDK_RAG, hits)
    assert v.claims == [] and calls == []


def test_sentence_split_keeps_citations_and_drop():
    ans = "First fact here [P01-000]. Second fact [P02-004]. Third one."
    s = verify.split_sentences(ans)
    assert len(s) == 3
    assert verify.citations(s[0]) == ["P01-000"]
    claims = verify.parse_verification({"claims": [{"claim": "b", "sentence_ids": [2], "verdict": "NOT_FOUND"}]}).claims
    assert "Second" not in verify.drop_sentences(ans, claims, {"NOT_FOUND"})


def test_markdown_lists_survive_and_headings_drop():
    ans = "# Answer\n\nIntro fact [P01-000]:\n\n1. **First**: one thing [P01-000].\n2. **Second**: other thing [P02-004]."
    s = verify.split_sentences(ans)
    assert s[0].startswith("Intro fact") and len(s) == 3
    claims = verify.parse_verification({"claims": [{"claim": "b", "sentence_ids": [3], "verdict": "NOT_FOUND"}]}).claims
    out = verify.drop_sentences(ans, claims, {"NOT_FOUND"})
    assert out.splitlines() == ["Intro fact [P01-000]:", "1. **First**: one thing [P01-000]."]


def test_idk_with_commentary_is_still_idk():
    assert verify.is_idk("I don't know based on the provided papers. " + "The passages discuss other things. " * 20)
    assert not verify.is_idk("The method uses three bins [P01-000].")


def test_complete_retries_transient_json_decode(monkeypatch):
    import json as _json
    import sys
    import types

    calls = {"n": 0}

    class Resp:
        usage = types.SimpleNamespace(prompt_tokens=1, completion_tokens=1)
        choices = [types.SimpleNamespace(message=types.SimpleNamespace(content="ok"))]

    def fake_completion(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _json.JSONDecodeError("Expecting value", "", 0)
        return Resp()

    fake = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **kw: 0.0,
                                 suppress_debug_info=False)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr(llm, "_record", lambda call: None)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.complete("hi").text == "ok" and calls["n"] == 2
