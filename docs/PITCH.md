# NeuroRoute: 10-slide hackathon outline

> ⚠️ **SIMULATED: MOCK NUMBERS, NOT REAL.** Generated from an LLM_PROVIDER=mock run to show the layout. Run `python eval/run_benchmark.py --ablations --plots` with API keys, then `python scripts/make_docs.py`.

Judged on technical implementation 25%, innovation 20%, impact 20%, user experience 15%, scalability 10%, presentation 10%. Slides 1-5 follow the submission format ([https://snh.hiringspectov.com/submission/format/](https://snh.hiringspectov.com/submission/format/)); slides 6-10 cover the judged topics; the AI-track checklist is the appendix. Every number is read from `results/final_summary.csv` by `scripts/make_docs.py` (percentages such as "51% cheaper" are arithmetic on its values). Fill in the [BRACKETED] fields.

## Slide 1 · 01 Basic Information

**Title:** NeuroRoute: the cheapest model pipeline that is confidently right

1. Full name: [YOUR NAME] · Track: AI · Project ID: [PROJECT ID] · Project title: NeuroRoute
2. **96.3% accuracy (95% CI 92.6%–99.1%) at $1.33 per 1,000 queries (95% CI $0.865–$1.87)**
3. 51% cheaper than running the full pipeline on every query, 45% cheaper than always calling the large model, on 108 held-out test questions

**Image:** `docs/assets/neuroroute-hero.png` (full-bleed banner; the headline sits over its lower third)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 2 · 02 Problem & Context

**Title:** One pipeline for every question is cheap and wrong, or right and expensive

1. Problem: always the small model costs $0.025 per 1,000 queries and gets 60.2% right; always the large model $2.42 and 67.6%; the full pipeline (retrieval + calculator + large model + verifier) 93.5%, but $2.73 and 2,609 ms on every question, trivial or not
2. Users: teams shipping LLM features (support bots, internal knowledge assistants, health, legal and finance Q&A) and the platform owners who pay for inference
3. Why it matters: inference cost and latency grow with every query, and a wrong answer to a dose or a legal deadline is expensive · Mapped challenge: [HACKATHON CHALLENGE]

**Image:** `docs/assets/neuroroute-screenshot-landing.png` (one example card per routing path)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 3 · 03 Solution Overview

**Title:** Route each question to the cheapest path that is confidently right

1. Estimate difficulty and risk, build a pipeline for this question only, check confidence, and climb one rung (small → retrieval + medium → large → multi-model + verify) only when needed
2. Technologies: Python, Streamlit, FastAPI (OpenAI-compatible API), Groq and Gemini models, ChromaDB or TF-IDF retrieval, Tesseract OCR, Docker, GitHub Actions
3. Built during the hackathon: [CONFIRM] the router, the live dashboard, the HTTP API, the held-out benchmark with ablations, and the test suite

**Image:** `docs/assets/neuroroute-screenshot-escalation.png` (one question climbing a rung, with the reason)

## Slide 4 · 04 Track-specific guidance: AI

**Title:** Architecture: one router in front of GenAI, RAG and a verifier

1. AI approach: GenAI model ladder, RAG over private documents, multimodal input (OCR), an LLM verifier and self-consistency sampling, chosen per question
2. AI-powered components: risk and difficulty estimator, graph builder with a per-question budget, multi-signal confidence, escalation policy, threshold optimizer, semantic cache
3. The router is cheap: the estimator is 3.9% of NeuroRoute's cost and 13.9% of its latency

**Image:** `docs/assets/neuroroute-architecture.png` (right half; text on the left)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 5 · 05 Impact & Demo Summary

**Title:** Live demo: one click, watch it route

1. Demo flow: Easy fact (one small-model node) → Forced escalation (climbs a rung, says why) → Risky medical (straight to multi-model + verify; under a cost cap, held for human review)
2. What to notice: the graph fills node by node, each node shows its model, latency and cost, and the meter tracks savings against always calling the large model
3. Impact: 45% lower cost than always-large at 96.3% vs 67.6% accuracy · differentiators: slide 8

**Image:** **[LIVE DEMO PLACEHOLDER]**: switch to the dashboard (`make app`); fallback `docs/assets/neuroroute-live-router.gif` or `docs/media/demo.mp4`
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 6 · Results

**Title:** Results: 96.3% accuracy at $1.33 per 1,000 queries

1. NeuroRoute 96.3% at $1.33 · full pipeline 93.5% at $2.73 · fixed RAG + large 91.7% at $2.60 · always-large 67.6% at $2.42 · always-small 60.2% at $0.025
2. Cost: the 95% CI's upper bound ($1.87) is below every large-model baseline · Accuracy: the CI (92.6%–99.1%) includes the full pipeline's 93.5%, so comparable, not better
3. Average latency 1,352 ms vs 2,609 ms for the full pipeline (tail latency: slide 10)

**Image:** `results/pareto.png` (full width)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 7 · Calibration and ablation

**Title:** Confidence is what makes the cheap path safe

1. Calibration (left): reported confidence against actual accuracy; points above the diagonal mean under-confidence, which causes the unnecessary escalations
2. Ablation (right): each stage switched off in turn; read the accuracy drop for each stage off the chart
3. In the full system 43.5% of questions escalate, 2.8% of hard questions misroute, and 10.2% are held for a person

**Image:** `results/calibration.png` (left half) and `results/ablation.png` (right half)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 8 · Innovation

**Title:** Ideas beyond a model router: risk, review, budgets, learning

1. Risk is its own axis: an easy dose question is still high risk, so it is verified however simple it looks
2. Human-review exit: a high-risk answer still below the bar is held for a person (10.2% of test questions), not shown as confident · Budget mode: per-query cost and latency caps; it takes the most capable tier that fits, or stops and says so
3. Adaptive thresholds: each risk tier's confidence bar learns from labelled outcomes in the query log

**Image:** `docs/assets/neuroroute-screenshot-review.png` (a dose question under a cost cap, held for review)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 9 · Scalability and production readiness

**Title:** Built to run as a service

1. Drop-in OpenAI-compatible HTTP API (change the base URL), request limits, timeouts, `/health` and `/metrics`; Docker image and CI on every push
2. Cheap at scale: the router costs 3.9% of spend; repeated low-risk questions come from the semantic cache with no model call; retries, provider failover and a disk cache
3. Observable and robust: every query logged with path, models, confidence, cost and latency; stress-tested on empty, oversized, injected and failing-provider inputs

**Image:** `docs/assets/neuroroute-screenshot-logs.png` (the query log)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Slide 10 · Limitations and roadmap

**Title:** What isn't proven yet, and what's next

1. Every number here is SIMULATED (mock models), and 108 test questions leave a wide accuracy CI (92.6%–99.1%)
2. p95 latency 4,714 ms vs 2,146 ms for always-large (2.2×); cost cut vs always-large 45%, short of the target; risk keywords are English only; no prompt-injection defence
3. Next: a live benchmark with real keys, per-domain calibration, verification in parallel to cut tail latency, a learned multilingual risk classifier

**Image:** `results/latency_tier.png` (where the latency goes, per tier)
**Footer:** SIMULATED: mock models, not real API results · source `results/final_summary.csv`

## Appendix · AI track checklist

* **Models used:** small `openai/gpt-oss-20b`; medium `openai/gpt-oss-120b`; large `gemini-3.5-flash`; verifier
  `openai/gpt-oss-120b`; the risk estimator and the calculator's extractor use the small model; the benchmark's
  free-text judge uses `openai/gpt-oss-120b`. All set in `.env` (`.env.example`).
* **Model / provider:** Groq (small, medium, verifier, judge) and Google Gemini (large), with failover between them.
* **Dataset(s):** an invented knowledge base (`data/docs`: products, teams, drugs, policies) and evaluation set
  (`eval/dataset.json`), split into dev (tuning) and a held-out test split of 108 questions; public subsets of
  GSM8K, Natural Questions and PubMedQA (`docs/benchmarks.md`).
* **Fine-tuning:** none; the models are used as hosted.
* **Training time:** no model training. The thresholds are tuned on the dev split (`scripts/tune.py`), and a small
  learned router is trained on dev (`scripts/train_learned_router.py`). [Training time: not measured; time it with
  `time make tune` if the form needs a figure.]
* **Token usage (2-3 scenarios):** not in `results/final_summary.csv`. Measure each scenario:
  `SEMANTIC_CACHE=false python scripts/ask.py --json "What is the capital of Canada?" | python -c "import json,sys; t=json.load(sys.stdin)['trace']; print(sum(x['input_tokens'] or 0 for x in t), sum(x['output_tokens'] or 0 for x in t))"`
  (repeat with "How much does Helix Orbit Pro cost per month?" and "What is the maximum daily dose of Zorvatin for
  adults?"). It prints input and output tokens of the answer path; in mock mode they are simulated.
* **End-to-end latency:** NeuroRoute average 1,352 ms, p95 4,714 ms
  (SIMULATED).
* **GPU + VRAM / memory:** none; the models are hosted APIs, and the router, retrieval and OCR run on CPU.
  [Memory: not measured.]
* **Embedding / vector DB:** ChromaDB with its default local MiniLM sentence embeddings (all-MiniLM-L6-v2, cosine);
  a TF-IDF index when ChromaDB or the model is unavailable. The semantic cache uses the same embeddings.
* **RAG / Agent / Multimodal pipeline:** retrieval over `data/docs` (two-hop when one document points to another)
  feeding the model; claim-level checks of RAG answers against the sources; OCR for attached images; an LLM
  verifier and cross-model agreement on high-risk questions; escalation up the ladder with a shared budget.
