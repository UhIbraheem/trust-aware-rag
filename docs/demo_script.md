# Live demo script (2:00)

Two working examples: **① Verified answer** and **② Planted conflict**. **③ Missing evidence** is the bonus
if you are ahead of time, or the swap-in if ② misbehaves. Every example is one click: the buttons fill
in the question, the system, and the right index for you. No typing on stage.

## Before class (10 minutes, do it at home first too)

1. In a terminal: `cd ~/Downloads/CAP5602_TrustIssues/trust-aware-rag && make demo`
   (the same as `uv run streamlit run app.py`). Open **http://localhost:8501**.
2. Zoom the browser to about **125%** (Cmd +) so the back row can read it. Hide the bookmarks bar.
3. Click ①, ② and ③ once each, so you've seen every result and the models are warm.
   This costs about 3 cents in total; your spend is at $3.33 of the $10 cap.
4. Check the internet (hotspot if the campus Wi-Fi blocks things). The app needs to reach Anthropic.
5. **The class computer has the slides, not the app.** Ask the professor before class whether you can plug in
   your laptop for the demo, or run the whole talk from your laptop.
6. Fallback: the sidebar toggle **"Replay saved runs (offline)"** shows recorded runs of all three examples
   instantly, with no internet or API key. The app also switches to the saved run on its own if a live call fails
   (it then says "saved run" next to the badge). If even the laptop fails, stay on slide 8 and talk through it.

Only the Anthropic key is needed for the demo. Gemini is only the grader for `make eval`; the demo never calls it.

---

## The script

**[0:00–0:10] Orient**

> This is our prototype. On the left is the corpus: 18 research papers on LLM reliability, cut into 591 chunks.
> Every answer goes through the four steps across the top: retrieve, generate, verify, decide.

**[0:10–0:55] Example ①: Verified answer.** Click **① Verified answer**.

> First, a normal question: what does the CRAG retrieval evaluator do, and what actions can it trigger?

*While the spinner runs (about 5–20 s):*

> Right now it's retrieving five chunks, drafting an answer with a citation after every sentence,
> and then a second call is checking every single claim against those chunks.

*When it lands, point at each part:*

> Green badge: **ANSWER**. Every citation here points to a real chunk of the CRAG paper.
> Here's the trust report: **100% support**, every claim checked. Scroll down and you can see each claim,
> its verdict, and the exact chunk that backs it. One round, under a cent, and about twenty seconds.

**What to expect:** green ANSWER · 7–9 claims, all "Supported" · citations `[P03-008]` (and sometimes `[P03-010]`)
· pipeline chip "Round 1 → answer" · ~5,000 tokens · ~$0.008. The claim count changes a little run to run; that's normal.

**[0:55–1:45] Example ②: Planted conflict.** Scroll up, click **② Planted conflict**.

> Now the interesting one. We planted five passages in the corpus that contradict the real papers.
> Notice the sidebar switched to the "conflict" index. I'm running plain conventional RAG
> and our Trust-Aware system side by side, on a question that hits one of those planted passages.

*When both land (about 10–20 s):*

> On the left, conventional RAG answers confidently, and it presents the planted sentence,
> "standard RAG approaches have proven robust even when documents are partially relevant", as what the paper says.
> No warning at all.
>
> On the right, Trust-Aware returns **FLAG CONFLICT**. Scroll down: here's the claim, the planted passage that says it,
> and the real CRAG paper contradicting it: a low-quality retriever introduces irrelevant information and leads to hallucinations.
> Instead of picking a side silently, it shows the user both sources.

**What to expect:** left = green ANSWER citing `[X05-000]` (the planted chunk) · right = purple FLAG CONFLICT,
support 75% (3/4), "Round 1 → flag conflict" · a "Conflicting evidence" panel with
**Says [X05-000] · planted passage** and **Contradicted by [P03-003]**.

**[1:45–2:00] Wrap and hand off**

> So it answers when the evidence holds up, and it raises a flag when the evidence disagrees.
> Imasha will now show how often that actually happens across our whole test set.

---

## Bonus / swap-in: ③ Missing evidence (about 40 s)

Click **③ Missing evidence**.

> What learning rate and batch size did SeaKR use on MS MARCO? The papers don't say.
> Watch: it finds nothing supporting, writes two new sub-questions, searches again, twice,
> and then it **abstains** and tells you exactly what it searched for, instead of making up a number.

**What to expect:** amber ABSTAIN · 3 rounds · 0% support · "Also searched for: SeaKR retriever fine-tuning learning rate MS MARCO;
SeaKR retriever fine-tuning batch size MS MARCO" · chips "Round 1 → retrieve more", "Round 2 → retrieve more", "Round 3 → abstain" · ~$0.012.

## If something goes wrong on stage

| What happens | Say / do |
|---|---|
| Spinner past 30 s | "It's checking every claim; this is the cost we measured." If it's still going at 40 s, flip **Replay saved runs** on and click the button again. |
| Red ERROR badge | Turn on **Replay saved runs**, click the same button: "Here's the recorded run of the same question." |
| ② answers instead of flagging | Be honest; it's in our results: "It catches planted conflicts 2 of 5 times; this is the limitation Kevin covers." Then run ③. |
| Laptop / projector won't switch | Stay on slide 8 and talk through the three boxes. |

## Likely Q&A about the demo

- **"Why is it slower?"** It makes extra calls to verify, and sometimes to retrieve more. That costs about 4× conventional RAG per question in our evaluation.
- **"Who checks the checker?"** The verifier is the same model family; that's why grading uses Gemini, a different family. Hand-checking the judge is listed as future work.
- **"Does it always catch conflicts?"** No. It flagged 2 of the 5 planted conflicts (40%) versus 0% for conventional RAG. Sometimes the planted chunk and the real one aren't both retrieved.
