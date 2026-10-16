"""Result shape for all four systems, with the LLM and retriever replaced by fakes."""
import dataclasses

import pytest

from tarag import llm, systems
from tarag.llm import Call

VERIFY_OK = ('{"claims": [{"claim": "The sorter uses three bins.", "sentence_ids": [1], '
             '"supporting": ["P01-000"], "contradicting": [], "verdict": "SUPPORTED"}]}')
VERIFY_CONFLICT = ('{"claims": [{"claim": "The sorter uses three bins.", "sentence_ids": [1], '
                   '"supporting": ["P01-000"], "contradicting": ["P02-004"], "verdict": "SUPPORTED"}]}')
VERIFY_NONE = ('{"claims": [{"claim": "The sorter uses three bins.", "sentence_ids": [1], '
               '"supporting": [], "contradicting": [], "verdict": "NOT_FOUND"}]}')


@pytest.fixture
def fake(monkeypatch, hits):
    def install(verify_reply):
        def complete(text, **kw):
            p = kw.get("purpose")
            reply = {"verify": verify_reply, "subquestions": '{"subquestions": ["how many bins"]}'}.get(
                p, "The sorter uses three bins [P01-000].")
            return Call(model="fake", purpose=p, tokens_in=100, tokens_out=20, cost_usd=0.001,
                        latency_s=0.01, text=reply)
        monkeypatch.setattr(llm, "complete", complete)
        monkeypatch.setattr(systems, "retrieve", lambda q, k=None, index="main": [h for h in hits])
    return install


EXPECTED = {f.name for f in dataclasses.fields(systems.Result)}
REQUIRED = {"answer", "decision", "claims", "citations", "rounds", "tokens", "cost_usd", "latency_s", "trace"}


@pytest.mark.parametrize("name", systems.SYSTEMS)
def test_result_shape(fake, name):
    fake(VERIFY_OK)
    r = systems.run(name, "How many bins?")
    assert r.error is None
    assert REQUIRED <= set(r.to_dict()) == EXPECTED
    assert r.decision in {"ANSWER", "ABSTAIN", "FLAG_CONFLICT"}
    assert r.tokens > 0 and r.cost_usd > 0 and r.latency_s >= 0 and r.trace


def test_trust_aware_answer(fake):
    fake(VERIFY_OK)
    r = systems.run("trust_aware", "How many bins?")
    assert r.decision == "ANSWER" and r.rounds == 1 and r.citations == ["P01-000"]
    assert "Support 100%" in r.trust_report


def test_trust_aware_conflict(fake):
    fake(VERIFY_CONFLICT)
    r = systems.run("trust_aware", "How many bins?")
    assert r.decision == "FLAG_CONFLICT" and r.conflicts and "Contradicted by [P02-004]" in r.answer


def test_trust_aware_abstains_after_two_extra_rounds(fake):
    fake(VERIFY_NONE)
    r = systems.run("trust_aware", "How many bins?")
    assert r.decision == "ABSTAIN" and r.rounds == 3
    assert sum(s["step"] == "subquestions" for s in r.trace) == 2


def test_rag_verify_deletes_not_found(fake):
    fake(VERIFY_NONE)
    r = systems.run("rag_verify", "How many bins?")
    assert r.decision == "ANSWER" and r.answer == ""
