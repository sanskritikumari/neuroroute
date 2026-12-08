# <img src="docs/assets/neuroroute-logo.svg" alt="" width="40" height="40" align="top"> NeuroRoute

NeuroRoute answers each question on the cheapest model pipeline that is confidently right, and climbs to retrieval,
bigger models and a verifier only when confidence is low or the stakes are high.

<!-- headline:start -->
**96.3% accuracy (95% CI 92.6%–99.1%) at $1.33 per 1,000 queries (95% CI $0.865–$1.87): 51% cheaper than running the full pipeline on every query (93.5%, $2.73) and 45% cheaper than always calling the large model (67.6%, $2.42), on 108 held-out test questions.** **SIMULATED** (mock models).
<sub>Source: `results/final_summary.csv` (`scripts/final_summary.py`). CIs: percentile bootstrap, 10,000 resamples of the test questions.</sub>
<!-- headline:end -->

<p align="center"><img src="docs/assets/neuroroute-live-router.gif" alt="The live router: a high-risk medical question; the stages tick through estimating, building the graph, executing and checking confidence while the execution graph fills in node by node, then the answer and the HIGH RISK banner" width="760"></p>

## Try it in 30 seconds

```bash
git clone https://github.com/sanskritikumari/neuroroute.git && cd neuroroute
make install                  # .venv with Python 3.11+, pinned requirements, a .env with no keys
make app LLM_PROVIDER=mock    # the dashboard: open http://localhost:8501, click any of the six example cards
```

No API key needed: mock mode simulates the models and labels everything **SIMULATED**. The install takes about
30 s with a warm pip cache and a few minutes the first time (about 900 MB). `make test` runs the ~730 tests (about
9 minutes). Needs Python 3.11+ and `make`; on Debian / Ubuntu also `sudo apt install python3.12-venv`. Windows,
Docker, the HTTP API and real models: [docs/deployment.md](docs/deployment.md).

## The problem

One fixed pipeline for every question is either cheap and wrong or right and expensive. On the 108 test questions
([results](#results)): always calling the small model costs $0.025 per 1,000 queries and gets 60.2% right; always
calling the large model costs $2.42 and gets 67.6%, because it can't see the private documents; running retrieval,
a calculator, the large model and a verifier on every query (the "kitchen sink") gets 93.5% but costs $2.73 and
takes 2,609 ms on average, for "What is the capital of Kenya?" as much as for a drug dose. The target was at least
95% of always-large's accuracy at 50% lower cost.

## Architecture

```mermaid
flowchart TB
    Q([Query + optional image]) --> SC{"<b>Semantic cache</b><br/>same question answered before?<br/>low risk only"}
    SC -- "hit: $0, no model call" --> A
    SC -- miss --> E["<b>Complexity & risk estimator</b><br/>heuristics + 1 small-LLM call<br/>difficulty and risk are separate axes"]
    E --> G["<b>Graph builder</b><br/>picks the nodes for this query<br/>+ a per-query budget"]
    G --> X["<b>Executor</b><br/>runs the DAG stage by stage,<br/>passes outputs forward, enforces the budget"]
    X --> C{"<b>Confidence check</b><br/>verifier · grounding · log-probs ·<br/>cross-model · self-consistency if unsure"}
    C -- "≥ threshold for the risk tier" --> A([Answer + full trace])
    C -- "low confidence, or high risk" --> P["<b>Escalation policy</b><br/>small → RAG + medium → large → multi-model + verify"]
    P -- "next tier · same budget · earlier results reused" --> X
    P -- "top tier, still unsure, high risk" --> H([Needs human review])
    A --> L[("logs/runs.jsonl")] --> O["<b>Threshold optimizer</b><br/>learns from labelled outcomes"]
    O -. "new thresholds" .-> C
    A -. "confident, low-risk answers" .-> SC
    X <--> K
    subgraph K [Components]
        direction TB
        S["small LLM · Groq gpt-oss-20b"]
        M["medium LLM · Groq gpt-oss-120b"]
        LG["large LLM · Gemini 3.5 Flash"]
        R["RAG · ChromaDB or TF-IDF over data/docs"]
        CA["calculator · safe AST evaluation"]
        V["verifier · gpt-oss-120b"]
        OC["OCR · local Tesseract"]
        S ~~~ M ~~~ LG ~~~ R ~~~ CA ~~~ V ~~~ OC
    end
```

The dashboard (`app.py`) and the OpenAI-compatible API (`api.py`) call the same `neuroroute()` function; every model
call goes through one provider layer with retries, failover and a disk cache. Details:
[docs/architecture.md](docs/architecture.md).

## How it works

**Routing.** A cheap estimator (heuristics plus one small-model call) scores each question on two separate axes,
difficulty and risk (medical, legal, financial, other), and flags whether it needs the private docs, a calculator or
the attached image. A graph builder turns that into a small pipeline for this question only, with its own cost and
latency budget: "capital of Kenya" is one small-model call, a word problem is calculator → small model, a dose
question is retrieval → large model → verifier. The estimator costs 3.9% of NeuroRoute's total cost and 13.9% of its
latency.

**Confidence.** After each attempt a score combines an independent verifier's verdict, how well the answer is
grounded in the retrieved sources, token log-probabilities, agreement between models and the model's own stated
confidence; self-consistency sampling is added only when those disagree. The score is compared with a threshold per
risk tier: the riskier the question, the more confidence it needs. At confidence ≥ 0.8 answers were right 99% of the
time ([calibration](#calibration)).

**Escalation.** Below the threshold the question moves up one rung (small → retrieval + medium → large →
multi-model + verify), reusing what already ran; high-risk questions go straight to the top rung. 43.5% of test
questions escalated at least once. It stops at the first confident answer, when the budget runs out, or at the top;
a high-risk answer still below the bar is held for human review (10.2% of test questions). Every run is logged, and
the thresholds learn from labelled outcomes. Step by step: [docs/REFERENCE.md](docs/REFERENCE.md).

## Results

Five systems on 108 held-out test questions (36 easy, 36 moderate, 36 high-risk); thresholds were tuned on a separate
dev split, never on these ([evaluation method](docs/evaluation_method.md)).

| System | What it runs on every question |
|---|---|
| Always small / Always large | the small / large model alone |
| Fixed RAG + large | retrieval → large model |
| Kitchen sink | retrieval + calculator → large model → verifier |
| **NeuroRoute** | only what the estimator asks for, escalating on low confidence or high risk |

<!-- results:start -->
> ⚠️ **SIMULATED: MOCK NUMBERS, NOT REAL.** Generated from an LLM_PROVIDER=mock run to show the layout. Run `python eval/run_benchmark.py --ablations --plots` with API keys, then `python scripts/make_docs.py`.

108 questions per system, test split (held out), from `results/final_summary.csv`. Brackets: 95% bootstrap CI.

| System | Accuracy | Cost / 1k queries | Avg latency | p95 latency | Escalated | Router overhead (cost · latency) | Misroute | Human review |
|---|---|---|---|---|---|---|---|---|
| Always small | 60.2% | $0.025 | 170 ms | 189 ms | 0.0% | 0.0% · 0.0% | 56.9% | 0.0% |
| Always large | 67.6% | $2.42 | 1,908 ms | 2,146 ms | 0.0% | 0.0% · 0.0% | 0.0% | 0.0% |
| Fixed RAG + large | 91.7% | $2.60 | 1,922 ms | 2,168 ms | 0.0% | 0.0% · 0.0% | 0.0% | 0.0% |
| Kitchen sink | 93.5% | $2.73 | 2,609 ms | 2,862 ms | 0.0% | 0.0% · 0.0% | 0.0% | 0.0% |
| **NeuroRoute** | 96.3% (92.6%–99.1%) | $1.33 ($0.865–$1.87) | 1,352 ms | 4,714 ms | 43.5% | 3.9% · 13.9% | 2.8% | 10.2% |
<!-- results:end -->

* **Cost:** NeuroRoute's 95% CI upper bound ($1.87 per 1,000) is below every large-model baseline ($2.42–$2.73).
* **Accuracy:** the kitchen sink's 93.5% lies inside NeuroRoute's CI (92.6%–99.1%), so with 108 questions the
  accuracy edge over it is not established; over always-large (67.6%) it is.
* **Targets vs always-large:** cost 45% lower (target ≥ 50%: missed); average latency 29% lower (1,352 vs
  1,908 ms); but p95 latency is 2.2× higher (4,714 vs 2,146 ms), the price of climbing the ladder.
* *Misroute* = hard questions answered wrong on the cheap path. *Human review* = answers held back for a person.

### Cost vs accuracy

<!-- pareto:start -->
![Cost vs accuracy](results/pareto.png)

NeuroRoute is outside the shaded target zone (≥ 95% of always-large accuracy at ≤ 50% of its cost): 142% of the accuracy at 55% of the cost.
<!-- pareto:end -->

### Calibration

<!-- calibration:start -->
![Calibration](results/calibration.png)

Expected calibration error **0.096**; mean confidence 0.88 vs accuracy 0.96, so it is under-confident by 9 points. At confidence ≥ 0.8 it is right **99%** of the time (n = 97 of 108). Source: `results/per_query.csv`.
<!-- calibration:end -->

### Ablation

The same router with one stage switched off, on the same questions (`results/summary.csv`).

<!-- ablation:start -->
| Variant | Removed | Accuracy | Δ accuracy | High-risk | Cost / 1k | Avg latency | Escalation | Misroute |
|---|---|---|---|---|---|---|---|---|
| **NeuroRoute** | nothing | 96.3% | — | 92% | $1.33 | 1.35 s | 44% | 2.8% |
| NeuroRoute, no confidence check | confidence check | 83.3% | -13.0 pts | 83% | $0.725 | 0.90 s | 0% | 20.8% |
| NeuroRoute, no escalation | escalation | 82.4% | -13.9 pts | 81% | $0.853 | 0.95 s | 0% | 20.8% |
| NeuroRoute, no risk estimator | risk estimator | 94.4% | -1.9 pts | 86% | $0.175 | 0.77 s | 56% | 5.6% |
| NeuroRoute, no graph builder | graph builder | 91.7% | -4.6 pts | 86% | $1.51 | 1.49 s | 53% | 6.9% |
<!-- ablation:end -->

Public benchmark subsets (GSM8K, Natural Questions, PubMedQA): [docs/benchmarks.md](docs/benchmarks.md). Claim-level
checks of RAG answers: [docs/claims.md](docs/claims.md). The learned router and contextual bandit:
[docs/learning.md](docs/learning.md).

## What is simulated and what is real

**Every accuracy, cost and model-latency number in this README is SIMULATED** (`LLM_PROVIDER=mock`). Mock mode replaces only
the model calls; the router itself runs for real.

| Real in every mode | Simulated in mock mode |
|---|---|
| Estimator heuristics, graph builder, budgets, executor, confidence combination, escalation, human-review exit, threshold optimizer | Every model call: answers, verifier verdicts, the estimator's LLM opinion, the free-text judge |
| Safe calculator, retrieval over `data/docs`, local OCR, semantic cache, scoring, logging, dashboard, API | Each call's tokens, latency, log-probabilities and stated confidence (`config.MockConfig`) |

The simulator knows each question's reference answer and decides with a seeded draw, per model and difficulty tier,
whether a model gets it right. The results therefore show how the router behaves under those assumptions, not how
good real models are. The knowledge base and the 180 questions are invented on purpose, so no model can answer from
memory. Real numbers: none yet; add Groq and Gemini keys and run `scripts/reproduce.sh --live`
([docs/deployment.md](docs/deployment.md#live-mode)).

## Known limitations and failure analysis

**Where it failed** ([`results/failure_analysis.md`](results/failure_analysis.md), test split):

* **1 wrong-and-confident answer:** a legal question (how long copyright lasts) was scored low risk and accepted from
  the small model. Misroute rate 2.8% of hard questions.
* **31 unnecessary escalations:** the first answer was already right but scored below the bar. They cost $0.032 per
  1,000 queries and 173 ms per query on average: the router is under-confident (see [calibration](#calibration)).
* **Over-cautious review:** of the 11 answers held for human review, 10 were in fact correct (`results/summary.csv`).

**Known limitations** (the last four from `scripts/stress_test.py`, which passes 20 of 20 awkward inputs cleanly):

* **Simulated numbers, small test set.** 108 questions give a 6.5-point-wide accuracy CI (92.6%–99.1%).
* **Tail latency.** p95 4,714 ms vs 2,146 ms for always-large: an escalated question pays for every rung.
* **Risk detection is English keywords.** "How many pills is too many" (no drug named) and "¿Cuál es la dosis máxima
  de ibuprofeno?" both score as no risk, so they get no verifier and no review floor.
* **No prompt-injection defence.** The question reaches the models as written; mock models don't follow
  instructions, so mock runs can't show what real ones would do.
* **A hanging provider fails the query.** Each attempt waits the full 15 s provider timeout and is retried before
  failover, so the latency budget runs out first; the error names the cause and the API returns 502.
* **Non-English answer quality is untested**: the simulator only knows its English questions.

## Roadmap

* **Real numbers:** run the benchmark with API keys and regenerate every table from the new results.
* **Hit the 50% cost target** (45% now) by cutting the 31 unnecessary escalations: per-domain calibration of the
  confidence score.
* **Cut p95 latency** (4,714 ms): run self-consistency in parallel with the verifier; make each provider attempt's
  timeout follow the time left in the budget.
* **A learned, multilingual risk classifier** trained on logged runs, to replace the keyword lists.
* **API:** authentication, streaming, multi-turn conversations.

Done so far, step by step: [docs/PROGRESS.md](docs/PROGRESS.md).

## Project structure

```
neuroroute/
├── app.py                  Streamlit demo: Live Router · Benchmark · Logs tabs
├── pipeline.py             neuroroute(query): the whole system in one call
├── config.py               every model, price, threshold, budget and retry setting (env-overridable)
├── executor.py             runs the DAG, passes outputs forward, enforces the budget, traces every node
├── confidence.py           multi-signal confidence score
├── escalation.py           the escalation ladder and its stop rules
├── logger.py               one JSONL record per query
├── router/                 estimator.py · graph_builder.py · budget.py · optimizer.py (thresholds) ·
│                           learned.py (learned router) · bandit.py (contextual bandit)
├── components/             small / medium / large LLM, rag, calculator, verifier, ocr, claims (claim-level checks),
│                           semantic_cache, providers (failover, backoff), llm_cache, simulator (mock mode)
├── ui/                     view.py (all display logic, no Streamlit) · demo.py (replay cache) ·
│                           theme.py (every colour, spacing, radius, shadow and type size) · styles.css
├── eval/                   build_kb · build_eval_dataset · build_synthetic · splits (the dataset generators) ·
│                           dataset.json (180 Qs) · splits.json (dev / test) · scoring · baselines ·
│                           run_benchmark.py · plots.py · tier_outcomes.py · public.py + public/ (GSM8K,
│                           Natural Questions, PubMedQA subsets)
├── scripts/                reproduce.sh (everything, one command) · final_summary · stress_test · smoke_test ·
│                           health_check · tune · ask ·
│                           make_docs · failure_analysis · adaptive_vs_static · optimize_thresholds ·
│                           train_learned_router · bandit_regret · claims_eval · regression_check · demo/
├── data/docs/              the private knowledge base RAG searches
├── results/                final_summary.csv (the README's numbers) · summary.csv · baseline_summary.csv (regression gate) · per_query.csv · *.png ·
│                           failure_analysis.md
├── docs/                   README.md (index) · architecture · benchmarks · learning · claims · deployment ·
│                           evaluation_method · REFERENCE (module by module) · PITCH · DEMO_SCRIPT ·
│                           media/ (demo.mp4, demo.gif, screenshots)
├── tests/                  ~730 offline tests (pytest), including a Streamlit AppTest of app.py
├── .github/workflows/ci.yml  pytest + smoke test (3.11, 3.12) · reproduce · benchmark regression gate · Docker
├── Dockerfile, docker-compose.yml  API + dashboard in mock mode (`docker compose up --build`)
├── Makefile                install · test · benchmark · app · api · reproduce · tune · regression · docker
├── requirements.txt        pinned versions
├── .env.example            every setting, with the API keys left blank (copy to .env, which git ignores)
└── LICENSE                 MIT
```

All documentation: **[docs/](docs/README.md)**.

## License

[MIT](LICENSE). Contributions welcome: `make test` and `make regression` must pass.
