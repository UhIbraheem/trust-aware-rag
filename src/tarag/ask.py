"""Ask a question from the terminal.

python -m tarag.ask --system trust_aware "What does CRAG's retrieval evaluator do?"
python -m tarag.ask --compare "..."
python -m tarag.ask --index conflict --system trust_aware "..."
"""
from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tarag.systems import LABELS, SYSTEMS, Result, run

console = Console()
COLORS = {"ANSWER": "green", "ABSTAIN": "yellow", "FLAG_CONFLICT": "magenta", "ERROR": "red"}


def show(r: Result) -> None:
    color = COLORS.get(r.decision, "white")
    console.print(Panel(r.answer or "[dim](no sentences survived verification)[/dim]",
                        title=f"{LABELS[r.system]}  [{color}]{r.decision}[/{color}]", expand=True))
    if r.error:
        console.print(f"[red]Error: {r.error}[/red]")
    if r.trust_report:
        console.print(f"[bold]Trust report:[/bold] {r.trust_report}")
    if r.claims:
        t = Table(title="Per-claim verdicts", show_lines=False)
        t.add_column("#", justify="right")
        t.add_column("Claim")
        t.add_column("Verdict")
        t.add_column("Supporting")
        t.add_column("Contradicting")
        for i, c in enumerate(r.claims, 1):
            vc = {"SUPPORTED": "green", "NOT_FOUND": "yellow", "CONTRADICTED": "red"}[c["verdict"]]
            t.add_row(str(i), c["claim"], f"[{vc}]{c['verdict']}[/{vc}]",
                      ", ".join(c["supporting"]), ", ".join(c["contradicting"]))
        console.print(t)
    if r.citations:
        ctx = {h["chunk_id"]: h for h in r.contexts}
        console.print("[bold]Citations:[/bold]")
        for cid in r.citations:
            h = ctx.get(cid)
            console.print(f"  [{cid}] " + (f"{h['title'][:70]} / {h['section'][:40]}" if h else "(not in context)"))
    console.print(f"[dim]tokens {r.tokens:,} | cost ${r.cost_usd:.4f} | latency {r.latency_s:.1f}s | "
                  f"rounds {r.rounds}[/dim]\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--system", default="trust_aware", choices=SYSTEMS)
    ap.add_argument("--compare", action="store_true", help="run all 4 systems")
    ap.add_argument("--index", default="main", choices=["main", "conflict"])
    ap.add_argument("--t-answer", type=float, default=None)
    ap.add_argument("--json", action="store_true", help="print raw Result JSON")
    a = ap.parse_args()
    for s in (SYSTEMS if a.compare else [a.system]):
        with console.status(f"Running {LABELS[s]}..."):
            r = run(s, a.question, index=a.index, t_answer=a.t_answer)
        if a.json:
            print(json.dumps(r.to_dict(), indent=2))
        else:
            show(r)


if __name__ == "__main__":
    main()
