"""Thin litellm wrapper: every call logs tokens, cost, and latency, and respects the spend cap."""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tarag.config import cfg, path

_PROMPT_DIR = Path(__file__).parent / "prompts"
_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Call:
    model: str
    purpose: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_s: float
    text: str


def prompt(name: str, **kw) -> str:
    """Load src/tarag/prompts/<name>.txt and fill in {placeholders}."""
    return (_PROMPT_DIR / f"{name}.txt").read_text().format(**kw)


def _spend_file() -> Path:
    p = path("logs")
    p.mkdir(parents=True, exist_ok=True)
    return p / "spend.json"


def total_spend() -> float:
    f = _spend_file()
    if not f.exists():
        return 0.0
    return float(json.loads(f.read_text()).get("total_usd", 0.0))


def _record(call: Call) -> None:
    with _lock:
        f = _spend_file()
        state = json.loads(f.read_text()) if f.exists() else {"total_usd": 0.0, "calls": 0}
        state["total_usd"] = state["total_usd"] + call.cost_usd
        state["calls"] = state["calls"] + 1
        f.write_text(json.dumps(state, indent=2))
        rec = asdict(call) | {"ts": datetime.now(timezone.utc).isoformat()}
        rec["text"] = rec["text"][:500]
        with open(f.parent / "llm_calls.jsonl", "a") as log:
            log.write(json.dumps(rec) + "\n")


def complete(text: str, *, model: str | None = None, purpose: str = "generate",
             max_tokens: int | None = None) -> Call:
    """One chat completion at temperature 0. Raises BudgetExceeded past budget.max_usd."""
    import litellm

    litellm.suppress_debug_info = True
    import logging
    logging.getLogger("LiteLLM").setLevel(logging.ERROR)  # e.g. Gemini 3 temperature deprecation notices
    c = cfg()
    model = model or c["models"]["generator"]
    cap = float(c["budget"]["max_usd"])
    spent = total_spend()
    if spent >= cap:
        raise BudgetExceeded(f"Spend cap reached: ${spent:.2f} >= ${cap:.2f} (config.yaml budget.max_usd)")

    t0 = time.time()
    kwargs = {}
    if c["models"].get("temperature") is not None:
        kwargs["temperature"] = c["models"]["temperature"]
    for attempt in range(4):
        try:
            resp = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": text}],
                max_tokens=max_tokens or c["models"]["max_tokens"],
                num_retries=3,
                **kwargs,
            )
            break
        except json.JSONDecodeError:
            # An empty/garbled HTTP body under load surfaces as a bare JSONDecodeError from the
            # provider client, which litellm's own retries don't cover. Nothing is billed; retry.
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    latency = time.time() - t0
    usage = resp.usage
    try:
        cost = float(litellm.completion_cost(completion_response=resp))
    except Exception:
        cost = 0.0
    call = Call(model=model, purpose=purpose, tokens_in=usage.prompt_tokens,
                tokens_out=usage.completion_tokens, cost_usd=cost, latency_s=latency,
                text=resp.choices[0].message.content or "")
    _record(call)
    return call


def extract_json(text: str) -> dict:
    """Parse the first {...} JSON object in a model reply (tolerates code fences)."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(s[start:end + 1])


def complete_json(text: str, *, model: str | None = None, purpose: str = "json",
                  validate=None, max_tokens: int | None = None) -> tuple[dict, list[Call]]:
    """Ask for JSON; parse (and optionally validate with a callable); one retry on failure."""
    calls = []
    attempt_text = text
    for attempt in range(2):
        call = complete(attempt_text, model=model, purpose=purpose, max_tokens=max_tokens)
        calls.append(call)
        try:
            data = extract_json(call.text)
            if validate:
                data = validate(data)
            return data, calls
        except Exception as e:
            if attempt == 1:
                raise ValueError(f"{purpose}: could not parse JSON after retry: {e}") from e
            attempt_text = (text + "\n\nYour previous reply could not be parsed "
                            f"({e.__class__.__name__}: {str(e)[:200]}). Reply again with ONLY the JSON object.")
    raise AssertionError("unreachable")
