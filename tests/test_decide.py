import pytest

from tarag.decide import ABSTAIN, ANSWER, FLAG_CONFLICT, RETRIEVE_MORE, decide, support_ratio
from tarag.verify import Claim


def c(verdict, sup=(), con=()):
    return Claim(claim="x", sentence_ids=[1], supporting=list(sup), contradicting=list(con), verdict=verdict)


def test_conflict_wins_over_everything():
    claims = [c("SUPPORTED", ["a"]), c("SUPPORTED", ["b"], ["c"])]
    assert decide(claims, rounds_used=0, t_answer=0.8) == FLAG_CONFLICT
    assert decide(claims, rounds_used=2, t_answer=0.8) == FLAG_CONFLICT


def test_answer_when_support_meets_threshold():
    claims = [c("SUPPORTED", ["a"])] * 4 + [c("NOT_FOUND")]
    assert support_ratio(claims) == pytest.approx(0.8)
    assert decide(claims, rounds_used=0, t_answer=0.8) == ANSWER


def test_retrieve_more_when_weak_and_rounds_left():
    claims = [c("SUPPORTED", ["a"]), c("NOT_FOUND")]
    assert decide(claims, rounds_used=0, t_answer=0.8) == RETRIEVE_MORE
    assert decide(claims, rounds_used=1, t_answer=0.8) == RETRIEVE_MORE


def test_abstain_when_weak_and_out_of_rounds():
    claims = [c("SUPPORTED", ["a"]), c("NOT_FOUND")]
    assert decide(claims, rounds_used=2, t_answer=0.8) == ABSTAIN


def test_no_claims_never_answers():
    assert support_ratio([]) == 0.0
    assert decide([], rounds_used=0, t_answer=0.0) == RETRIEVE_MORE
    assert decide([], rounds_used=2, t_answer=0.0) == ABSTAIN


def test_contradicted_without_support_is_not_conflict():
    claims = [c("CONTRADICTED", con=["a"])]
    assert decide(claims, rounds_used=2, t_answer=0.8) == ABSTAIN


def test_max_rounds_is_configurable():
    claims = [c("NOT_FOUND")]
    assert decide(claims, rounds_used=1, t_answer=0.8, max_extra_rounds=1) == ABSTAIN
