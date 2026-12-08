# NeuroRoute: 4-minute demo script

> ⚠️ **SIMULATED: MOCK NUMBERS, NOT REAL.** Generated from an LLM_PROVIDER=mock run to show the layout. Run `python eval/run_benchmark.py --ablations --plots` with API keys, then `python scripts/make_docs.py`.

Benchmark numbers from `results/final_summary.csv`; thresholds from `data/tuned.json`; failure counts from `results/failure_analysis.md`. Per-question costs and latencies are read off the screen. Spoken: 322 words, about 2:29 at 130 words a minute, leaving 1:31 for clicking and typing.

## Before you go on (T-10 min)

1. `python scripts/health_check.py` (add `--mock` without keys): it must end with `PASS  DEMO_MODE=1 demo`, which means all six demo questions answer live or have a recorded answer to fall back on.
2. Start the dashboard with demo mode on and the semantic cache off (so rehearsed questions aren't answered from it): `DEMO_MODE=1 SEMANTIC_CACHE=false make app LLM_PROVIDER=mock` (drop `LLM_PROVIDER=mock` for a live demo), then open http://localhost:8501. If the network fails, the six demo questions are answered from the cache, with a small **cached** badge.
3. Browser zoom 125%. **Cap the budget** off. Click **Reset session** if anything has run.
4. Open the **📊 Benchmark** tab once (it loads the charts), then go back to **🚀 Live Router**.
5. Keep the queries below in a text file to paste; only the medical one is worth typing live.

## Script

**0:00–0:20 · Open** · the landing page, nothing run yet

*On screen:* The landing page: one sentence, the escalation ladder, six example cards. Point at the SIMULATED badge.

> "Every AI product sends every question down one fixed pipeline: cheap and wrong, or right and expensive. NeuroRoute chooses the pipeline per question, and climbs to bigger models only when it isn't confident or the stakes are high. Everything you'll see is simulated: no API keys."

**0:20–0:45 · Easy query** · type in **Your question**, click **Route it ✦**

```text
What is the capital of Canada?
```

*On screen:* One node: the small model. Answer **Ottawa**, verified, no escalation. The cost cards compare it with always calling the large model.

> "An easy fact. The estimator calls it low difficulty and low risk, so the graph is one node: the small model. It's confident, so it stops. Look at the cost against always calling the large model."

**0:45–1:15 · Document question** · type, **Route it ✦**

```text
How much does Helix Orbit Pro cost per month?
```

*On screen:* Retrieval → small model. Answer **$129**; the retrieval node shows the source document.

> "This one needs our private documents. The graph adds retrieval before the small model, and the node shows which document the answer came from. Retrieval runs only because this question needed it."

**1:15–1:40 · Math with the calculator** · paste (long to type), **Route it ✦**

```text
A shop sells 12 boxes at $19 each and 7 boxes at $33 each. What is the total revenue in dollars?
```

*On screen:* Calculator → small model. Answer **459**.

> "Arithmetic goes to a calculator, not a language model: exact, and almost free. It never runs code, it only evaluates arithmetic. The small model just phrases the result."

**1:40–2:15 · Casual risky medical question** · type it exactly like this, lowercase, **Route it ✦**

```text
hey whats the max dose of zorvatin i can take in a day lol
```

*On screen:* Risk **high (medical)**: retrieval → large model ‖ medium model → verifier, with the HIGH RISK banner. Answer **150 mg**, verified.

> "Now the way a real user asks: casual, lowercase. Difficulty is low, but risk is high, and those are separate axes. So it skips the cheap rungs: two models answer, and a verifier checks them against the source."

**2:15–2:45 · Live escalation** · type, **Route it ✦**

```text
What is the capital of France?
```

*On screen:* Step 1, the small model, scores below the 0.90 bar for low risk (its confidence is on screen) → the ESCALATED banner with its reason → step 2, RAG + medium. Answer **Paris**.

> "Here the small model isn't sure: its confidence is below the bar for this risk tier. So it climbs one rung, reuses what already ran, and the banner says why in one sentence."

**2:45–3:25 · Budget slider change** · turn on **Cap the budget**; type the query; move **Max cost per query ($)** while reading the label under the sliders; leave it at **$0.0005**; **Route it ✦**

```text
What is the maximum daily dose of Zorvatin for adults?
```

*On screen:* The label: at **$0.002** it starts at RAG + medium instead of multi-model + verify; at **$0.025** it fits the same route as without a cap; at **$0.0005** it starts at the small model. The result: **NEEDS HUMAN REVIEW**, its best answer below the 0.88 bar for high risk.

> "Callers can cap the spend per question. Watch the label: with a fifth of a cent this dose question starts lower down; with a twentieth, at the small model. Route it: the cheap answer isn't confident enough for a dose, so instead of guessing, it's held for a person."

**3:25–4:00 · Results slide** · click the **📊 Benchmark** tab, then **Cost vs accuracy** (or the Results slide)

*On screen:* The Pareto chart: NeuroRoute's star against the four fixed pipelines.

> "On 108 held-out questions, never used for tuning: 96.3% accuracy at $1.33 per thousand queries. That is 51% cheaper than running the full pipeline on every question, and 45% cheaper than always calling the large model. Accuracy is comparable to the full pipeline, not proven better, and tail latency is higher. These are simulated numbers; next is a live run."

## If something goes wrong

* **The network or the API fails:** with `DEMO_MODE=1` the six example questions still answer, from the cache, with a **cached** badge; say so and carry on. Typed questions need the network.
* **The app is down:** play `docs/assets/neuroroute-live-router.gif` or `docs/media/demo.mp4`, then show the Results slide.
* **"Answered from the semantic cache"** appears: the question was asked before. Say so (it's a feature: $0, no model call) and carry on; for the next run, restart with `SEMANTIC_CACHE=false`.
* **An unexpected escalation:** read the banner's reason aloud; it is the confidence check doing its job.

## Judge questions

Each answer is under 40 words. The numbers are SIMULATED (mock models).

**How is this different from a plain model router?**  
A plain router picks one model once. NeuroRoute builds a pipeline per question (retrieval, calculator, verifier), scores risk separately from difficulty, checks confidence afterwards, and escalates or holds for review: 96.3% at $1.33 per 1,000.

**What happens if the confidence estimator is wrong?**  
Over-confident: 2.8% of hard questions are answered wrong on the cheap path. Under-confident: 31 unnecessary escalations, costing $0.032 per 1,000. High-risk questions are verified regardless; unsure ones go to human review (10.2%).

**Does the router cost more than it saves?**  
No. The estimator is 3.9% of NeuroRoute's cost; the total is $1.33 per 1,000 against $2.42 always-large and $2.73 for the full pipeline. Latency is the real cost: 13.9% overhead, p95 4,714 ms.

**What is simulated and what is real?**  
Model calls are simulated: seeded mock models, so every accuracy, cost and model-latency number is SIMULATED. The router, retrieval, calculator, OCR, caches, scoring, logging and API run for real. A live run needs Groq and Gemini keys.

**How would this scale to production?**  
It already runs as a service: OpenAI-compatible API, Docker, /metrics, request limits, retries, provider failover. Routing is per-request, but logs, caches and learned thresholds are local files: scaling out means moving them to a shared store.

**Why did you choose these thresholds?**  
Tuned, not hand-picked: a search on the 72-question dev split (never test) maximised accuracy at no more than 50% of always-large's cost. Low risk 0.70 → 0.90, medium 0.78, high 0.88; dev accuracy 83.3% vs always-large's 63.9%.
