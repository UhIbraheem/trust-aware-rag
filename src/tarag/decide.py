"""The Decide step: fixed rules from context/shared/04_build_spec.md.

support = (# claims SUPPORTED) / (# claims)
if any claim has a supporting AND a contradicting chunk: FLAG_CONFLICT
elif support >= T_answer:                               ANSWER
elif rounds_used < max_extra_rounds:                    RETRIEVE_MORE
else:                                                   ABSTAIN
"""
from __future__ import annotations

ANSWER = "ANSWER"
RETRIEVE_MORE = "RETRIEVE_MORE"
FLAG_CONFLICT = "FLAG_CONFLICT"
ABSTAIN = "ABSTAIN"


def support_ratio(claims) -> float:
    """Share of claims marked SUPPORTED. An answer with no claims (e.g. "I don't know") scores 0."""
    if not claims:
        return 0.0
    return sum(c.verdict == "SUPPORTED" for c in claims) / len(claims)


def has_conflict(claims) -> bool:
    return any(c.supporting and c.contradicting for c in claims)


def decide(claims, rounds_used: int, t_answer: float, max_extra_rounds: int = 2) -> str:
    """rounds_used = number of extra retrieve-more rounds already done (0 on the first pass)."""
    if has_conflict(claims):
        return FLAG_CONFLICT
    if support_ratio(claims) >= t_answer and claims:
        return ANSWER
    if rounds_used < max_extra_rounds:
        return RETRIEVE_MORE
    return ABSTAIN
