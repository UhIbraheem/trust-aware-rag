# Ibraheem's script: slides 4–8 (about 5:45, demo included)

Final presentation rules: **15 min talk + 5 min Q&A**, all members present, group number on slide 1.
The deck's speaker notes add up to about 15:05 already, so this script trims slides 4–7 by about 30 seconds
to make room for a full 2-minute live demo. Target times are in brackets; the running clock assumes
Brian and Kevin hand you the floor at about **3:20**.

| Slide | Target | Clock at end |
|---|---|---|
| 4 System Architecture | 1:00 | 4:20 |
| 5 What we built | 1:15 | 5:35 |
| 6 Four systems | 0:45 | 6:20 |
| 7 Challenges | 0:45 | 7:05 |
| 8 → live demo (separate script) | 2:00 | 9:05 |

---

## Slide 4 · System Architecture [1:00]

> Thanks, Kevin. So here's the loop our system runs for every question.
>
> First, **retrieve**: we pull the five most relevant chunks from our paper collection.
> Then **generate**: the model writes an answer using only those chunks, and it has to cite a chunk after every sentence.
>
> Then the part that makes it trust-aware: **verify**. One extra model call breaks the answer into small, atomic claims
> and labels each one *supported*, *contradicted*, or *not found*, with the chunk ids it used.
>
> Finally, **decide**, using fixed rules, not another model.
> If any claim has evidence both for and against it, we **flag a conflict** and show both sides.
> If at least **80%** of claims are supported, we **answer**.
> If not, we write new sub-questions, **retrieve more**, up to two extra rounds,
> and if the support is still weak, we **abstain** and tell you what we searched for.

## Slide 5 · What we built [1:15]

> Under the hood: we turn each PDF into Markdown and strip the reference lists, so citations don't pollute retrieval.
> We split papers by section into roughly 500-token chunks, embed them locally with bge-small, and store them in Chroma.
>
> The verifier is a single JSON call per answer, checked against a schema, with a retry if the model returns bad JSON.
>
> All four systems share one interface. The evaluation runner grades every answer and logs tokens,
> cost, and latency for every single model call. We have **38 automated tests**, including one for every branch of
> the decision rules, and a hard **$10 spending cap** that's checked before every call.
> The whole project, every experiment included, cost under four dollars in API calls.

## Slide 6 · Four systems, each adding one step [0:45]

> To see what each step actually buys us, we compare four systems, each adding one step.
> **Direct LLM** has no retrieval at all. **Conventional RAG** retrieves and cites, and to keep it fair,
> it's also allowed to say "I don't know." **RAG plus Verification** runs our verifier but only deletes unsupported sentences.
> And **Trust-Aware** runs the full loop.
>
> Everything runs on Claude Haiku 4.5 at temperature zero, and answers are graded by Gemini,
> a different model family, so the system isn't grading its own work.

## Slide 7 · Challenges we solved [0:45]

> A few real problems we hit. arXiv rate-limited our downloader, so it falls back to the regular site,
> and we re-rank search results with embeddings because date-sorted search returned off-topic papers.
> PDF parsing produced junk table chunks and missed some reference sections.
> The judge was the hardest part: a free tier capped at 20 requests a day, plus overload errors,
> so we added retries. And running evaluations in parallel corrupted the index until we added a lock.

## Slide 8 · System Demonstration [hand-off line, ~5 s]

> These are the three behaviors we built for. Rather than just describe them, let me show you it running.

→ Switch to the browser with the app already open, then follow **`docs/demo_script.md`**.
If the switch or the internet fails, stay on this slide and talk through its three boxes (the slide was written as the backup).

After the demo, hand off:

> That's the system. Imasha will now walk you through how we tested it and what we found.
