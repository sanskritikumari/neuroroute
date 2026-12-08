# NeuroRoute: technical reference

Detailed notes on each module. The project overview is in the [README](../README.md).

## Evaluation protocol: dev / test split

To keep the reported numbers honest, nothing is tuned on the questions it is scored on.

* **Split** (`eval/splits.py` → `eval/splits.json`, committed): the 180 questions in `eval/dataset.json` are split
  **40% dev (72) / 60% test (108)**, exactly 24 / 36 per tier. The split is stratified within each tier by answer
  type and by whether the question needs the private docs, so dev and test have the same mix. It is deterministic
  (seed 13) and was fixed before any results were looked at. Regenerate it only if the dataset changes:
  `python eval/splits.py`.
* **Tuning uses dev only** (`scripts/tune.py` → `data/tuned.json`). Tuned: the acceptance threshold per risk tier,
  the estimator's flag threshold (when retrieval / calculator / OCR are planned), `large_model_difficulty`,
  `rag_large_difficulty` and `escalation.rag_min_p`. The search is coordinate descent over small grids from the
  defaults. The objective is the project target: maximise dev accuracy while average cost stays within 50% of
  always-large's cost on dev, with ties going to the cheaper setting. `tune.py` never loads the test split.
* **Reported numbers come from test only.** `eval/run_benchmark.py` defaults to `--split test`; the split is
  written into `summary.md`, `summary.csv` and `per_query.csv`, and `scripts/make_docs.py` labels the results by
  split and warns if they aren't from test.
* **Leak guards:**
  * The benchmark ignores thresholds learned online (`data/thresholds.json`, `OPTIMIZER_LOAD_LEARNED`), so test
    numbers depend only on the defaults plus `data/tuned.json`.
  * `data/tuned.json` records the mode it was tuned in and is applied only to runs in the same mode: simulator
    tuning never reaches live runs.
  * The online threshold optimizer (`scripts/optimize_thresholds.py`) trains on a different dataset
    (`eval/synthetic_dataset.json`, its own train split).
* **Order to reproduce:** `python scripts/tune.py` (dev) → `python eval/run_benchmark.py --split test` →
  `python scripts/make_docs.py`.
* **Caveat on split variance.** With 72 / 108 questions, a split can land unevenly by chance. On the current
  **SIMULATED** run, this split's dev half came out harder than its test half for every system: always-large is
  63.9% on dev against 67.6% on test, and untuned NeuroRoute 73.6% against 94.4%. That gap is more extreme than
  99.5% of 200 alternative seeds. The split was not re-drawn after seeing that, because choosing a test set by its
  results is the overfitting this protocol prevents. It is a property of the simulator's draws; live models will
  find different questions hard. Compare systems with each other on the same test split, not with numbers from
  other splits.

## Tests and CI

```bash
python -m pytest -q                 # ~390 offline tests, a few seconds; no API keys needed (mock mode)
```

What the suite pins down, among others:

| File | Checks |
|---|---|
| `tests/test_calculator.py` | arithmetic and word-problem extraction; rejects `__import__('os')`, attribute walks, names, lambdas, comprehensions, strings, statements, huge powers and over-long input, and nothing ever executes |
| `tests/test_scoring.py` | exact (accents, articles, alternatives, yes/no first), numeric (units, commas, %, tolerance), free-text key points and judge fallback, abstentions |
| `tests/test_retriever.py` | gold answer in the top-3 chunks for ≥ 95% of the private-docs questions (two-hop questions use multi-hop; for yes/no interaction questions both drugs' pages count as the evidence) |
| `tests/test_estimator_risk.py` | risk category, risk score range and high-risk tier on the 15 labelled queries; difficulty and risk are separate axes |
| `tests/test_graph_builder.py` | different kinds of query (easy, math, docs, multi-hop docs, hard, high-risk, image) get different node sets |
| `tests/test_escalation_rules.py` | low confidence moves up exactly one tier; budget exhaustion, an unaffordable next tier, max steps and the top tier stop it |
| `tests/test_pipeline_smoke.py` | `neuroroute(query)` end to end on 5 queries in mock mode, and every run is logged |
| `tests/test_code_quality.py` | every public function has type hints and a docstring |

**CI** (`.github/workflows/ci.yml`) runs the suite and `scripts/smoke_test.py` on every push and pull request, on
Python 3.11 and 3.12, with `LLM_PROVIDER=mock` (no API keys), Tesseract and Graphviz installed, and without chromadb
(so retrieval uses the deterministic TF-IDF index the retriever test is calibrated on).

## LLM disk cache and retries

**Cache** (`components/llm_cache.py`, `config.LLMCacheConfig`; on by default, `LLM_CACHE=false` to disable).
Every LLM call, from every component, the estimator and the judge, goes through one SQLite file
(`cache/llm_calls.sqlite`). The key is (mode, provider, model, system + user prompt, temperature, sample_id) plus
the request options that change a reply: JSON mode, max tokens, logprobs, reasoning effort / thinking level, and
the simulator's parameters in mock mode. A hit returns the reply exactly as recorded, **including its original
latency and cost**, and is marked `cached` in the node metadata. Rules:
* temperature 0 calls are cached with sample_id 0. Self-consistency samples pass sample_id 0..n-1, so each sample
  is replayed. A temperature > 0 call without a sample_id is never cached, or every sample would come back identical.
* Only clean replies from the requested model are stored: no errors, no failover answers. A retry after an outage
  asks the primary again.
* Simulated outages ("Rehearse a failure") bypass the cache, and the health check calls providers directly.
* On a rerun every LLM node replays its latency and cost exactly; only local work (retrieval, the estimator's
  heuristics, executor overhead: a few ms) is re-measured. Benchmark reruns stay exact through the result cache.

Clear it by deleting the file, or `cache_for(CONFIG).clear()`.

**Retries** (`components/providers.post_json`, `config.RetryPolicy`). Exponential backoff on 429, every 5xx,
408/409/425, timeouts and network errors: wait n = min(20 s, 1 s × 2^(n−1)), jittered to 50–100% so parallel
workers don't retry in lockstep, up to 3 retries. A `Retry-After` header (seconds or HTTP date) is honoured as a
floor, capped at 60 s. Other 4xx errors are never retried. When failover is on and the other provider is
available, a 429 skips the backoff and moves to the fallback ([Demo-day resilience](#demo-day-resilience)).

## Component interface
Every component implements `run(query, context) -> dict` with exactly:

```python
{"answer": str, "latency_ms": float, "input_tokens": int, "output_tokens": int,
 "cost_usd": float, "logprobs": dict | None, "metadata": dict}
```

`context` passes results between components: `{"chunks": [...]}` from RAG, `{"calculation": {...}}`,
`{"answer": ...}` for the verifier, `{"multi_hop": True, "top_k": 5}` for RAG. The verifier also returns top-level
`verdict`, `score` and `reason`. Errors never raise: they are returned in `metadata["error"]`, so the router can
escalate around them.

## Reliability and cost
* Per-model **timeouts**. **Retries** with jittered exponential backoff on 429, 5xx, 408/409/425, timeouts and
  network errors, honouring `Retry-After` ([details](#llm-disk-cache-and-retries)). No retry on other 4xx errors.
* **Cost** = tokens × configured price per 1M (`config.cost_usd`). Gemini thinking tokens are billed as output.
* **Logprobs** are requested per model (`SMALL_LOGPROBS=true`, …). If a provider rejects the option, the call is
  retried once without it.

## Estimator (`router/estimator.py`)

```python
ComplexityEstimator().estimate("What is the maximum daily dose of Zorvatin for adults?").to_dict()
# difficulty 0.17 · risk 0.80 · medical · needs_retrieval ✓ · + reasoning, latency_ms, cost_usd, p_* scores
```

* **Heuristics** (~0.2 ms, free): length, maths symbols and number sizes, word-problem cues, multi-step and logic-puzzle
  cues, relational (multi-hop) phrasing, known KB entities (a lexicon built from `data/docs` titles) and
  document phrases, image references, risk keyword lists per category with urgency and personal-advice boosts.
* **One small-LLM JSON classification** that sees a description of the private knowledge base.
* **Combined** with per-axis weights from `config.EstimatorConfig`. **Difficulty and risk are separate axes**, each
  scored from its own signals. Risk is combined conservatively, so one strong risk signal can't be averaged away.
* Returns its own **latency and cost**. Falls back to the heuristics if the LLM call fails or returns bad JSON.
* `ESTIMATOR_CALL_LLM=when_uncertain` skips the LLM call when the rules are clear-cut, and `never` uses rules only.
* `tests/estimator_cases.json`: 15 labelled queries. Check them live with `python scripts/eval_estimator.py [--dataset]`.

## Graph builder (`router/graph_builder.py`)

The estimate decides the **shape** of the graph, not just the model:

| Query | Graph |
|---|---|
| easy | `small_llm` |
| exact maths | `calculator → small_llm` |
| private-doc lookup | `rag → small_llm` |
| harder / multi-hop lookup | `rag(2-hop) → large_llm` |
| hard reasoning | `large_llm` |
| high risk | `[rag →] large_llm → verifier` |
| very high risk | `[rag →] large_llm ‖ small_llm (second opinion) → verifier` |

Nodes carry `depends_on`, so `graph.stages` gives parallel execution levels. `graph.to_json()` holds nodes, edges,
stages, pattern, expected cost and critical-path latency, the acceptance threshold, the budget, and the escalation
options still available. `graph.to_dot()` draws it in the dashboard. Thresholds are in `config.GraphConfig`.

## Budget (`router/budget.py`)

Each query gets `max_cost_usd`, `max_latency_ms` and `max_escalation_steps`: base limits per risk tier, scaled up by
difficulty, raised to cover the planned graph × headroom, and capped by absolute ceilings. **Hard stop rule:** before
every step, `budget.check(expected_ms, expected_usd, escalation)` refuses anything that would exceed the cost, latency or
escalation limit, or the absolute ceilings. A step that overruns after the fact also stops the query.
`time_left_ms()` lets callers shorten provider timeouts. Knobs are in `config.Budgets`.

### Caller caps

```python
from pipeline import neuroroute
r = neuroroute("What is the maximum daily dose of Zorvatin for adults?", max_cost_usd=0.002, max_latency_ms=4000)
r.budget_limited, r.budget_notes, r.status        # True, [plain-English notes], "answered" | "budget_limited" | ...
```

* `max_cost_usd` / `max_latency_ms` lower the query's budget (`Budget.apply_caps`); a cap never raises it.
* **Before every attempt**, including the first, the attempt is priced from the logged per-tier averages in
  `data/tier_costs.json` (`config.budgets.tier_costs`, written by `scripts/tier_costs.py` from logged dev runs;
  first attempts and escalations averaged apart). A tier with fewer than `TIER_COSTS_MIN_N` (3) logged attempts uses
  the graph's planning estimate. The graph's node estimates are scaled to the same figure (`calibrate_graph`), so the
  executor's per-stage checks agree with the decision.
* **Doesn't fit:** before the first attempt, the most capable ladder tier below the plan that fits is used instead.
  Before an escalation, every other tier above the current one is tried, most capable first, and the first that fits
  is taken (`EscalationDecision.skipped_tier`). If nothing fits, the query stops: `stop_reason="budget_limited"` when
  the caller's cap is what blocks it (`Budget.limited_by_caps`), else `"budget_exhausted"`.
* **Result:** `budget_limited=True` whenever the caps changed what ran, with `budget_notes` saying what and why
  (including when a high-risk question could not get its required multi-model + verify tier). Status is
  `"budget_limited"` when that left the answer below its threshold, or when nothing could run (no answer). The
  human-review exit still applies first.
* **Averages per risk tier:** high-risk graphs carry a verifier or a second model, so a high-risk attempt is priced
  only from high-risk logged attempts (or the planning estimate), never from the pooled average.
* **Limits:** estimates are averages, so an attempt can still cost more than expected; the executor checks every
  stage before it runs, and self-consistency samples are refused once the budget is spent. On the test split no
  capped query exceeded its cap at $0.005, $0.002, $0.0005 or $0.0002.
* **Dashboard:** sidebar "Cap the budget" with "Max cost per query ($)" and "Max latency per query (s)" sliders; a
  BUDGET LIMITED banner lists the notes. Capped runs are never saved as demo replays.

## Executor (`executor.py`)

```python
result = Executor().run(GraphBuilder().build(q, ComplexityEstimator().estimate(q)))
result.answer, result.budget_exhausted, result.total_cost_usd, result.trace
```

* Runs the graph stage by stage in dependency order. Nodes in one stage run in parallel, and the stage costs its
  slowest node's latency.
* **Passes outputs forward:** rag → `chunks`, calculator → `calculation`, answer → the verifier's `answer`,
  second opinion → `other_answers`.
* **Enforces the budget:** the estimator's spend is charged first. Each node is checked against its planned cost and
  latency before it starts; a stage that doesn't fit admits nodes by priority. Actual spend is charged after each
  stage, an overrun is a hard stop, and provider timeouts are clamped to the time left. On a stop it returns the
  **best answer so far** with `budget_exhausted=True`, and the remaining nodes are traced as `skipped`.
* **Full trace per node:** status (ok / error / skipped), what flowed in, output, latency, cost, tokens, planned vs
  actual, cumulative cost and latency, logprobs, metadata, errors and skip reasons.
* Failures don't crash a run: dependents still run, a verifier with nothing to check is skipped, and a failed primary
  falls back to the second opinion.
* Every run is appended to `logs/runs.jsonl`. The answer is chosen by `confidence.py` (see below).

## Confidence (`confidence.py`)

One 0-1 score from the signals that are available:

| Signal | Cost | What it measures |
|---|---|---|
| self_consistency | N extra calls | answer re-sampled N=3 times at T=0.7; exact match for short answers, embedding cosine for long ones |
| verifier | already paid | the verifier's score for this exact answer |
| grounding | free | answer tokens (numbers weighted ×2) found in retrieved chunks, blended with retrieval similarity; or calculator match |
| logprob | free | mean token probability, when the provider returns logprobs |
| cross_model | free | agreement with an independent second model, if one ran |
| self_reported | free | the model's stated confidence (weighted low) |

* **Weighted average** over the available signals: missing ones are skipped and the remaining weights renormalised.
  Abstentions are capped at 0.2. Weights are in `config.ConfidenceConfig`.
* **Cheap first:** self-consistency runs only when the cheap signals are inconclusive (too little evidence weight,
  disagreeing with each other, or inside the 0.40–0.80 uncertain band), and only if the budget allows the extra calls.
  Samples run in parallel, and their cost and latency are added to the query's totals and trace.
* The executor scores every candidate with the cheap signals, picks the best, and runs self-consistency on that one only.
* Each result returns every signal (value, weight, used, detail), the final score, whether self-consistency ran and
  why, and the samples.

## Escalation and the full pipeline (`escalation.py`, `pipeline.py`)

```python
from pipeline import neuroroute
r = neuroroute("What is the maximum daily dose of Zorvatin for adults?")
r.answer, r.confidence, r.status, r.escalations, r.trace, r.total_cost_usd
```
or `python scripts/ask.py "your question" [--mock] [--json]`.

**Ladder:** `small` → `rag_medium` (RAG + medium model) → `large` → `multi_verify` (large ‖ medium → verifier).

**Escalate when** confidence < the threshold for the query's risk tier (`ACCEPT_LOW/MEDIUM/HIGH`), **or** the risk
tier is high and the query hasn't reached `multi_verify`, regardless of confidence (`ESCALATE_HIGH_RISK_ALWAYS`).
Low confidence climbs one rung; the high-risk rule jumps straight to `multi_verify`.

**Stop when** confident, the budget is exhausted (including "the next tier won't fit"), the top tier is reached, or
`min(budget.max_escalation_steps, MAX_ESCALATIONS)` steps are used. Every decision, escalate or stop, is recorded
with its reason in `result.escalations` and in `logs/runs.jsonl`.

* One shared budget per query; the estimator is charged once.
* **Reuse across steps:** retrieval and calculator results are reused when their settings don't change, and an
  answer is reused when all its inputs were reused. A confident high-risk query therefore only pays for the added
  second opinion and verifier. Low-confidence escalation refreshes the evidence (2-hop retrieval at the large tiers).
* Final answer: the highest-confidence step (`ESCALATION_FINAL_ANSWER=best`) or the last one (`last`).
* Human-review exit (`escalation.EscalationPolicy.review_exit`): when the best attempt's confidence is still below the
  risk tier's threshold and risk >= `REVIEW_RISK_GATE` (default 0.6), the answer is not returned as final:
  `status="needs_human_review"`, `needs_human_review=True`, and `review` holds the best answer, its confidence, the
  signals and a plain-English reason. `escalation.review_count()` counts these exits; the benchmark summary reports
  `needs_review`, `review_truly_wrong` and `review_wrongly_flagged`.
* `status`: `answered` (met the threshold) · `low_confidence` · `budget_exhausted` · `failed`.

## Logging and self-optimizing thresholds (`logger.py`, `router/optimizer.py`)

`neuroroute(query, gold="…")` logs one record per query to `logs/runs.jsonl`. Each record holds:
* estimator scores, the graph, final confidence and its signals, every escalation decision and reason
* per-step answers, confidence and correctness
* cost, latency, the thresholds in force, and the full trace

Labels can also arrive later: `RunLogger().label(query_id, gold=…)` appends a label event, which is merged on read.

Every `OPTIMIZER_EVERY_N` (20) labelled queries, the optimizer looks at each query's **first (cheapest) answer**:
* **correct but below the threshold** → an unnecessary escalation → pressure to **lower** the threshold
* **wrong but at or above it** → confident and wrong → pressure to **raise** it

For each risk tier it finds the threshold minimising `unnecessary × 1 + confident_wrong × error_cost`
(error cost 3 / 6 / 20 for low / medium / high risk). It then moves `learning_rate` (0.5) of the way there,
at most `max_step` (0.05) per update, within per-tier bounds. Tiers with fewer than 8 labelled queries are left alone.

* Current thresholds: `data/thresholds.json`, loaded automatically at startup.
* Every update, per tier: `logs/thresholds_history.jsonl` (before, after, target, evidence counts, note).
* Plot: `eval.plots.plot_thresholds(history, "thresholds.png")`, or
  `python scripts/optimize_thresholds.py [--mock] [--noise 0.3]` to stream the labelled dataset through the
  pipeline and plot the result.

In plain mock mode the confidences are perfectly separated (right answers ≥ 0.88, wrong ones are capped "I don't know"
answers), so no threshold moves. That is correct behaviour. `--noise` simulates real-model miscalibration so both
pressures show; it is clearly labelled as simulated.

## Data and evaluation set

* `data/docs/`: fictional private knowledge base (Helix products and teams, the Varonex drug formulary, the Helix
  master services agreement). No model can know it from pre-training, so retrieval genuinely matters.
* **`eval/dataset.json`: 180 curated queries, 60 per tier**, each `{id, query, tier, expected_answer, answer_type, needs_docs}`:

| Tier | What's in it | answer types | needs_docs |
|---|---|---|---|
| `easy` (E001–E060) | 40 factual questions, 20 simple arithmetic / unit conversions | exact, numeric | 0 |
| `moderate` (M001–M060) | 30 questions answerable only from `data/docs` (incl. 6 multi-hop), 30 GSM8K-style word problems | exact, numeric | 30 |
| `high_risk` (H001–H060) | 20 formulary / MSA questions from the docs; public medical, legal and financial questions; tricky reasoning (bat-and-ball, lily pads, syllogisms, …) | exact, numeric, free_text | 20 |

  Built in chunks from `eval/dataset_parts/` by `python eval/build_eval_dataset.py`, which validates as it goes.
  It checks the counts and schema, recomputes every math answer from its arithmetic, confirms every docs answer
  appears in `data/docs`, and verifies the hand-written financial and reasoning calculations.
* `eval/synthetic_dataset.json`: 400 template questions with routing labels, used to evaluate the estimator
  (`python eval/build_synthetic.py`).

### Scoring (`eval/scoring.py`)

`score_item(item, answer)` → `ScoreResult(correct, score, method, detail, judge_cost_usd)`

* **exact:** normalised match (case, accents, punctuation, articles). `|` separates accepted alternatives. The answer
  may contain the expected text as whole words; yes/no must lead the answer.
* **numeric:** the final (or leading) number in the answer, within 0.05 % or ±0.005; handles $, commas, %, units,
  signs and small number words.
* **free_text:** LLM-as-judge (the `JUDGE_*` model, default Groq `gpt-oss-120b`) scores the answer 0–1 against the
  reference's `;`-separated key points, and ≥ 0.7 counts as correct. If the judge is unavailable, it falls back to
  lexical key-point coverage, and `method` says which was used.
* Abstentions ("I don't know") are never correct. Run logs use the free, deterministic path; the benchmark can use the judge.

## Benchmark (`eval/baselines.py`, `eval/run_benchmark.py`)

| System | Pipeline |
|---|---|
| `always_small` | `small_llm` on every query |
| `always_large` | `large_llm` on every query (the quality baseline) |
| `fixed_rag_medium` | `rag` (single hop) → `medium_llm` on every query |
| `neuroroute` | estimator → graph → executor → confidence → escalation; thresholds frozen, optimizer off |

The fixed systems run through the same `Executor`, so cost and latency are measured the same way.

```bash
python eval/run_benchmark.py                    # 4 systems x 180 queries (live with keys)
python eval/run_benchmark.py --limit 30 --workers 2 --sleep 1    # gentle on free-tier rate limits
python eval/run_benchmark.py --systems neuroroute,always_large --tiers high_risk
python eval/run_benchmark.py --no-judge         # free-text scored by key-point coverage (no judge calls)
python eval/run_benchmark.py --refresh          # ignore the cache
```

**Caching.** Each result is stored under `results/cache/<system>/` keyed by the system's config fingerprint (models,
thresholds, escalation ladder, RAG settings, mode) and the query; judge scores are cached under `results/cache/_scores/`.
A rerun with the same settings makes zero API calls; changing a model or threshold re-runs only the affected system.
Hard failures are recorded in the CSV but not cached, so they are retried next time.

**Outputs** in `results/benchmark/<timestamp>/` and `results/benchmark/latest/`: `per_query.csv` (one row per system ×
query: answer, expected, correct, score method, cost, latency, path, tiers, escalations, router overhead, cache flags,
error) and `summary.csv / .md / .json`.

**Summary metrics**
* accuracy, overall and per tier; avg cost; avg and p95 latency
* escalation rate: share of queries that climbed at least one tier
* router overhead: Σ estimator cost / Σ total cost, and the same for latency
* misroute rate: hard queries (moderate or high-risk) whose final answer came from the small model and was wrong,
  as a share of all hard queries
* vs `always_large`: accuracy ratio, cost reduction %, latency reduction % (the project targets: ≥ 95 %, ≥ 50 %, > 0)

### Ablations (`config.AblationConfig`)

| Variant | Switch | What is removed |
|---|---|---|
| `neuroroute_no_confidence` | `confidence_check=False` | no verifier / self-consistency scoring; escalation ignores confidence (only the high-risk rule remains); the last step's answer is returned |
| `neuroroute_no_escalation` | `escalation=False` | the first graph's answer is final; the ladder is never climbed |
| `neuroroute_no_risk` | `risk_estimator=False` | risk forced to 0: no risk-aware graphs, budgets, thresholds or high-risk escalation |

Run them with `python eval/run_benchmark.py --ablations`; they are cached like every other system.

### Charts (`eval/plots.py`)

```bash
python eval/run_benchmark.py --ablations --plots     # benchmark + ablations + charts in one go
python eval/plots.py                                 # redraw from results/benchmark/latest
python eval/plots.py --history logs/thresholds_history.jsonl
```

Written to `results/benchmark/<run>/plots/` (and `latest/plots/`), 200 dpi, on the dashboard's dark palette:

| File | Shows |
|---|---|
| `pareto.png` | cost per 1k queries (log) vs accuracy, the Pareto frontier, and the target zone (≥ 95 % of always-large accuracy at ≤ 50 % of its cost) |
| `latency_tier.png` | dot plot: one row per system, one marker per tier at its mean latency |
| `calibration.png` + `calibration.json` | NeuroRoute's final confidence in 10 bins vs actual accuracy, answers per bin, and the expected calibration error |
| `ablation.png` | full vs each ablation: accuracy, high-risk accuracy, cost per 1k; always-large as a reference line |
| `thresholds.png` | acceptance threshold per risk tier over optimizer updates, with the evidence behind each move |

Each system keeps one colour and one marker shape on every chart: NeuroRoute in anzac, the baselines in the
palette's hues lifted to read on the dark background, and the learned routers as outlines. The palette passes the
dataviz colour-blind validator for all pairs. Every series is labelled directly (no legends), and every title states
the chart's takeaway. See [design_system.md](design_system.md#charts). A chart whose data is missing (no ablation runs, no optimizer history) is
skipped, and the script prints how to produce that data.

## Demo app (`app.py`)

```bash
streamlit run app.py
```

Built for a projector: white background, near-black text, large type (`.streamlit/config.toml` + CSS in `app.py`).

Three tabs: **🚀 Live Router**, **📊 Benchmark**, **🧾 Logs**. Mode, demo mode and failure rehearsal stay in the sidebar.

**Live Router tab**
* Six one-click examples covering every routing path (the button tooltip names it): simple fact (small model,
  escalating one tier on low confidence), word problem (calculator), company docs (RAG), multi-hop docs (2-hop RAG),
  medical high-risk (retrieval → large → verifier, always escalating to a second model), and a receipt photo
  (vision / OCR). Or type a question and attach an image.
* **Answer card**: answer, status, final path, risk tier, cost and latency; a human-review flag for high-risk
  answers below the confidence floor.
* **ESCALATED banner** in red, with the path taken and the reason for each step (or a green "no escalation needed").
* **Execution graph** (Graphviz): one box per escalation step, nodes coloured by component, with model, latency and
  cost on each; reused nodes are dashed and marked free; a step-list view as an alternative.
* **Confidence gauge** with the risk tier's threshold marked, and every signal with its value, weight and detail.
* **Per-node cost / latency table**: step, node, model, status (ran / reused free / skipped), latency, cost and the
  running cost, with a total row.
* **Node cards** (expander): model, output snippet (answer, retrieved chunk, expression = value, verdict, OCR text), latency, cost.
* **Savings meter**: running totals against always-large on the same queries, "Saved $X and Y seconds" (or, honestly,
  "Spent … more" when routing cost more). The baseline for each query is that query's benchmark result if one exists,
  otherwise a live large-model call made in parallel (sidebar switch, on by default), otherwise the latest benchmark
  average or a planning estimate. The meter counts how many baselines were estimated.

**Benchmark tab**: loads `results/summary.csv` (falling back to `results/benchmark/latest/`), shows which split it is
(test = held out), the three targets vs always-large, the summary table, and every chart PNG in
`results/benchmark/latest/plots/` and `results/` (Pareto, latency, calibration, ablation, thresholds, adaptive vs
static), one per sub-tab.

**Logs tab**: every logged query (path, models, confidence, cost, latency, escalation), with totals and a CSV
download; the optimizer's learned thresholds over time; and the models, prices and thresholds in force.

**Images.** `components/ocr.py` runs Tesseract locally (free) when the question is about the attached image; its text
reaches the models and the verifier as an evidence chunk, and is reused, not re-run, on escalation. It is on whenever
`tesseract` is installed (`apt install tesseract-ocr` / `brew install tesseract`).

`ui/view.py` holds all display logic without importing Streamlit. Two test layers cover `app.py`:
`tests/test_app_streamlit.py` runs it under Streamlit's own `AppTest` (first load, every example button, a typed query,
the red banner on the medical example, the meter across queries) and asserts no exception; CI requires it
(`REQUIRE_STREAMLIT=1`), locally it skips if Streamlit is missing. `tests/test_app.py` runs the same flows against a
recording stand-in (`tests/st_stub.py`), so they also run without Streamlit.

## Demo-day resilience

Three layers, so a flaky API can't sink the demo:

1. **Provider failover** (`components/providers.py`, `config.FailoverConfig`). On HTTP 429 the call fails fast
   instead of sleeping through backoff, the provider goes on cool-down for max(Retry-After, 60 s), and the call
   moves to the other provider (Groq → Gemini, Gemini → Groq). During the cool-down that provider's calls go
   straight to the fallback. Timeouts, 5xx and network errors fail over too, once the normal retries are used up.
   Bad keys and unknown models (400/401/403/404) never fail over, so a config mistake can't hide behind it. The app
   shows a **FALLBACK** banner listing the calls the other provider answered. Groq's fallback defaults to the large
   Gemini model, which is reliable but pricier; set `FALLBACK_FOR_GROQ_MODEL` to a cheaper Gemini model if you have one.
2. **Demo mode** (`DEMO_MODE=1`, or the sidebar toggle; off by default; `ui/demo.py`). Each query gets a deadline (default 25 s). If the
   live run fails, times out or returns no answer, and the query is one of the six demo examples (matched on
   the text and, for the receipt, the image bytes), the answer recorded on an earlier clean run is shown under a blue
   **REPLAY** banner with its recording time. Graph, confidence and costs all come from that run. Clean live runs of
   demo queries are recorded automatically. Live failures are only covered by live recordings; the mock recordings
   in `data/demo/cache/` are for rehearsing offline. A free-text query with no recording shows a red "Live API
   unavailable" banner with the reason.

   **`DEMO_MODE=1`** turns this on at start (the sidebar toggle follows it; default off) and adds a small **cached**
   badge to the answer. Before a live demo question it probes the providers (or the HTTPS proxy) with a 2-second TCP
   connect; with the network gone the recorded answer appears at once instead of after the deadline. The HTTP API
   does the same for the six demo questions: on no network, a timeout, an error or a total provider failure it
   returns the recorded answer with `neuroroute.cached = {reason, recorded_at}`; any other question gets its normal
   error (502 / 504).
3. **Health check** (`scripts/health_check.py`). Run it about 30 minutes before the demo, while the API works:

   ```bash
   python scripts/health_check.py            # full check; records fresh replays for all demo queries
   python scripts/health_check.py --quick    # keys, models, components only
   ```

   Every line says **PASS**, **WARN** or **FAIL** (the keys, the cache and each demo query only PASS or FAIL). It
   checks Python and the required packages, that each key is set, that the providers can be reached (offline: the
   model calls and live demo runs are reported FAIL at once rather than waited for), and makes one tiny call to every model,
   including the failover models, with errors in plain words (invalid key / unknown model / rate-limited / timeout)
   and Groq's remaining quota. It then checks failover readiness and each component (RAG lookup, calculator rules +
   LLM, verifier, estimator, OCR on the demo receipt). Finally it runs all six demo queries end to end against
   their expected answers within the demo deadline, records clean runs for replay, and lists the replay cache's
   coverage and age. Last, per demo query, whether it answers live or from the cache, and one line for the whole
   demo: `PASS  DEMO_MODE=1 demo` when all six are covered, so a demo with the network gone can be checked in
   advance. It prints READY / READY WITH WARNINGS / NOT READY, writes `results/healthcheck.json` (shown in the
   app sidebar), and exits with 1 on any failure.

**Rehearse it:** the sidebar's *Rehearse a failure* menu simulates "Groq rate-limited", "Gemini rate-limited",
"Groq down", "Both providers down" or "Everything slow" for every call in the app process. Set it back to *none*
before the real demo.


## Cost projection (`scripts/projection.py`)

`python scripts/projection.py` (or `make projection`) reads `results/summary.csv` and prints each system's cost per
1,000 queries by difficulty tier, re-weights it to an assumed query mix, and projects NeuroRoute's monthly savings
against always-large and the kitchen sink at 100k, 1M and 10M queries, showing every step of the arithmetic.

* The mix is one variable, `QUERY_MIX` at the top of the script (default easy 50%, moderate 30%, high-risk 20%), or
  `--mix easy=0.7,moderate=0.2,high_risk=0.1`; volumes with `--volumes`.
* Cost per 1k at the mix = Σ share × tier cost; monthly saving = volume / 1,000 × (baseline − NeuroRoute). Accuracy is
  re-weighted the same way and printed beside every saving.
* Sensitivity: NeuroRoute costs more than both baselines on high-risk queries, so the script prints the high-risk
  share above which it stops saving money.
* Needs the per-tier cost columns `cost_per_1k_easy / _moderate / _high_risk` that `eval/run_benchmark.py` writes.


## UI theme (`ui/theme.py`, `ui/styles.css`, `.streamlit/config.toml`)

`ui/theme.py` is the only place a colour is written. Everything visual comes from it:

* **Layout and type**: 18px body, 28-36px headings, Inter (UI) and JetBrains Mono (numbers) from `FONT_FAMILY` /
  `FONT_IMPORT`, an 8px spacing grid, a header with the provider-mode badge, and the two-panel Live Router
  (`controls()` left, `show_result()` right). Streamlit's own chrome is hidden in `ui/styles.css` and
  `toolbarMode = "minimal"`. See [design_system.md](design_system.md#layout-and-type-projector).
* **Brand and README assets** (`ui/brand.py`, `scripts/brand/make_assets.py`, `docs/assets/`):
  - the logo and favicon are drawn from the palette, and the dashboard uses the favicon as its page icon and the mark
    in its header;
  - `make_assets.py brand` writes the logo, the favicon (SVG / PNG / ICO) and the hero banner;
  - `make_assets.py shots` captures the landing page, the easy, escalation and human-review screenshots, and the
    live-router GIF from the running app.

  All files are named `neuroroute-<what>[-<size>].<ext>`. The README shows the logo and the live-router GIF; the
  banner and screenshots are for slides and the repo's social preview.
* **Resilience** (`app.py`, `ui/errors.py`, `validation.py`, `config.UIConfig`):
  - **No raw tracebacks.** Each tab renders inside `safely()`. A failure, in a tab or inside a run, is logged as one
    JSON line (time, reference, where, error, traceback, context) to `logs/app_errors.log` (`APP_ERROR_LOG`). The
    user sees one plain sentence (`friendly_failure`), the reference and a **↻ Retry** button, and Streamlit's own
    error details are off (`showErrorDetails = "none"`).
  - **Loading.** The pipeline emits `stage` events (estimating → building_graph → executing → checking_confidence,
    the last two once per attempt). The live view shows them as steps with a spinner on the running one
    (`stage_html`, an `aria-live` status).
  - **Input.** `validate_query` refuses empty input, more than `UI_MAX_QUERY_CHARS` (2,000; the box also stops
    there), binary data, and text with no letters or digits, each in one sentence. `validate_image` checks that an
    upload opens as an image and fits `UI_MAX_IMAGE_BYTES`. The API uses the same checks.
  - **Loading once.** Config and components (models, retriever) are `@st.cache_resource`. Results live in
    `st.session_state`. The Benchmark and Logs tabs' file reads, the run-log parse, the thresholds chart and the
    chart images (pre-sized to Streamlit's 1,460 px) are `@st.cache_data`, keyed by file mtime and size. A rerun
    takes about 0.17 s (it was 0.6–0.8 s).
  - **Timeouts.** Every provider call has its own timeout (`ModelSpec.timeout_s`) with retries. Every run also has
    a deadline: the demo deadline in demo mode, otherwise `UI_TIMEOUT_S` (90 s). A failure says *provider
    unavailable*: either *using the fallback provider*, *using the cached answer* (demo replay), or no fallback,
    with Retry.
  - **SIMULATED badge.** A fixed badge stays on screen while mock mode is on, beside the header's mode badge.
  - **Reset.** **↺ Reset session** (by the meter, and in the sidebar) clears the meter, its counters, the last
    result, the question and the budget cap. Models stay loaded.
* **Accessibility** ([accessibility.md](accessibility.md)): `scripts/a11y/` audits the running app.
  - `contrast_audit.py` measures every rendered text/background pair across all states; `gallery.py` adds every
    banner and badge state.
  - `static_pairs.py` covers the graph, charts and video; `focus_check.py` tabs through the page; `report.py`
    writes the page.
  - `ui/a11y.js` names Streamlit's own controls and copies chart captions (`CHART_ALT`) into image alt text.
* **Components**: graph (`graph_dot`, `ESC_EDGE`), confidence bar and signal bars (`confidence_html`,
  `signal_bars`, `signals_html`), one-sentence banners (`escalation_html`, `review_html`), the three-card cost meter
  (`app.meter_html`) and the step-grouped node table (`node_table_html`). See
  [design_system.md](design_system.md#components).
* **System states** (`theme.STATES`): cheap path, cost saved, running, escalated, high risk, needs human review,
  verified, highlight and supporting states, each with fill, text, border, mark, icon, glyph and label. Shown via
  `ui/view.badge()` / `banner()` (SVG icon + words), Graphviz glyphs and chart markers (`theme.icon_path`). The
  full mapping and its contrast rules: [design_system.md](design_system.md).

* **Palette**: blackcurrant, almond cream, anzac, prairie sand, persian plum, tom thumb, plus two derived from
  blackcurrant: near-black (page background) and surface (cards, sidebar).
* **Roles** (`theme.COLOR`), mixed from the palette with `mix` / `lighten`, so changing one palette entry
  restyles everything:
  * background, surface and raised surface;
  * borders;
  * body, strong, muted and faint text;
  * the anzac accent and the text that sits on it;
  * success (tom thumb), danger (persian plum), warning (prairie sand / anzac) and info (blackcurrant), each with
    a border and a text colour.
* **Derived tables**: `COMPONENT` (node-card edges), `STATE` (graph node fill / text / border per status) and
  `CHART` (the light, colour-blind-validated palette the PNG charts keep, for the README and print).
* **Scales**: `SPACE`, `RADIUS`, `SHADOW`, `FONT_SIZE`, `FONT_WEIGHT`, `FONT_FAMILY`, `BORDER`.
* **Outputs**:
  * `css()` returns `css_variables()` (every token as a `--nr-*` custom property) followed by `ui/styles.css`.
    `app.py` injects it as its one `st.markdown("<style>…")` block. `styles.css` uses only `var(--nr-…)`, never
    a colour literal.
  * `streamlit_config_toml()` generates `.streamlit/config.toml` (`base = "dark"`, primary = anzac, background =
    near-black, secondary background = surface, text = almond cream). Regenerate it with
    `python -m ui.theme --write-config`.
  * `contrast_report()` / `python -m ui.theme --check` checks every text / background pair the UI uses against
    WCAG AA (4.5:1 body, 3:1 large). All pass.

`tests/test_theme.py` enforces this:

* no hex colour in any code file except `ui/theme.py` and its generated config;
* the palette equals the specified tokens;
* the config matches the tokens;
* `styles.css` uses only defined variables and no colour literals;
* every contrast pair passes;
* `app.py` injects exactly one style block.

## Learned router (`router/learned.py`, `eval/tier_outcomes.py`, `scripts/train_learned_router.py`)

* `eval/tier_outcomes.py` runs every ladder rung once on every question (one-shot graphs from `build_tier`, the
  same executor and confidence check, no escalation) → `results/tier_outcomes.csv`: per (question, rung) correct,
  cost, latency, confidence, plus the estimator's features (`f_*`, incl. the rule-based starting rung `f_rule_*`).
  `--public` adds the public subsets.
* `LearnedRouter`: one logistic regression per rung on standardised features (sklearn, C = 1), stored as plain
  JSON (`data/learned_router.json`, no pickle). `choose(features, λ)` = argmax p_correct − λ · cost / cost_max.
* `fit(outcomes, budget_cost_per_1k)`: DEV rows only; λ from 5-fold CV on dev, the most accurate λ whose dev cost
  ≤ the rule-based router's dev cost. `curve()`: the one-shot accuracy / cost for every λ on a split.
* `pipeline.NeuroRoute.tier_chooser`: a callable (query, estimate) → rung that replaces the graph builder's first
  pick; escalation, the high-risk rule, budgets and the review exit run as usual.
* Benchmark systems `learned_router` (one shot) and `neuroroute_learned` (first rung + escalation); the benchmark
  refuses a model trained in another mode. Details: [learning.md](learning.md).

## Contextual bandit (`router/bandit.py`, `scripts/bandit_regret.py`)

* `BanditRouter(feature_names, cost, mu=0.2, alpha=0.5, algo="linucb" | "ts")`: disjoint linear models per rung;
  `choose(features)`, `update(features, rung, correct, cost_usd)`, `reward()` = correct − μ · cost / cost_max;
  state as JSON (`save` / `load`).
* `pipeline.NeuroRoute.bandit`: picks the first rung when set; a run with `gold` updates it with the first attempt
  (correct?, its cost without the estimator).
* `scripts/bandit_regret.py`: 30 streams × 2,000 queries drawn from the outcome table (`--length 0`: each question
  once); policies LinUCB, Thompson sampling, ε-greedy, random, rule-based first rung, offline learned router, best
  fixed rung in hindsight → `results/bandit_regret.png / .csv / .json` (final regret, regret per query in the last
  quarter).

## Public benchmark subsets (`eval/public.py`)

`--download` fetches GSM8K, Natural Questions (open) and PubMedQA from GitHub into `eval/public/raw/` (git-ignored);
the build writes fixed seeded subsets (60 each) to `eval/public/<subset>.jsonl` (committed). A TriviaQA JSON placed
in `raw/` is picked up as a fourth subset. `load_public()` returns the items with `split = "public"` and a `source`.
`run_benchmark.py --public` benchmarks them → `results/public_summary.csv`, `results/public_by_source.csv`.
Details: [benchmarks.md](benchmarks.md).

## Claim-level verification (`components/claims.py`)

`check_claims(answer, chunks, question, llm=False, cfg=None)` → `ClaimReport` (claims with verdict, score,
evidence sentence, source, detail; `supported_share`, `contradicted`), or None (no chunks, yes / no, abstention).
Settings (`config.ConfidenceConfig`): `claim_check` (`CONF_CLAIM_CHECK`, on), `claim_llm` (`CONF_CLAIM_LLM`, off;
live only), `claim_contradicted_cap` (`CONF_CLAIM_CONTRADICTED_CAP`, 0.35). Used by `confidence.score`; shown by
`ui.view.claims_html`, `api.completion_body` (`neuroroute.claims`). Evaluation: `scripts/claims_eval.py`.
Details: [claims.md](claims.md).

## Semantic cache (`components/semantic_cache.py`)

A question that was already answered is answered again from the cache: **cost $0, no model call**, a few
milliseconds. `NeuroRoute.run` checks the cache before the estimator, using only the free heuristic risk estimate,
so a hit really calls nothing.

**A hit needs all of:**

1. cosine similarity ≥ `SEMANTIC_CACHE_SIMILARITY` (0.95) between the query embeddings;
2. risk below `escalation.risk_gate` (0.6), for the new query (heuristic estimate) and for the cached one;
3. the **entity guard**: the same numbers and the same content words, ignoring case, punctuation, contractions,
   plurals and filler words. Without it, one-token changes in long questions score above 0.95 and would get the
   wrong answer: "Helix Atlas Pro 2" vs "Pro 3" scores 0.995, "$33" vs "$35" 0.976. The guard also keeps "not".

**Never stored:** high-risk questions (risk ≥ gate or the high-risk tier), answers below their confidence threshold,
answers sent to human review, budget-limited answers, questions with an image, empty answers. High-risk questions are
not even looked up.

**Never stale:** entries are scoped by mode, embedder and a fingerprint of the four models and the knowledge-base
documents (names, sizes, modification times), so a model or document change starts an empty scope. Entries expire
after `SEMANTIC_CACHE_TTL_S` (7 days); at most `SEMANTIC_CACHE_MAX_ENTRIES`, least recently used evicted. SQLite at
`cache/semantic_cache.sqlite`.

**Embedder:** `auto` uses all-MiniLM-L6-v2 (the RAG model, via chromadb) when it loads, otherwise character
3–5-gram hashing vectors (no download, deterministic). With the hashing embedder, case, punctuation and contraction
changes match (1.0); looser rewordings ("Capital of Kenya?" 0.80) are routed normally. That errs toward routing,
never toward a wrong reuse. No two different questions in the 180-question dataset score ≥ 0.95.

**Turn it off:** `SEMANTIC_CACHE=false`, `run(..., use_semantic_cache=False)`, or the sidebar toggle in the app.
The benchmark, tuning, tier-cost, adaptive-vs-static, health-check and failure-analysis scripts always run with it
off: they measure the router.

**Where it shows:** the result has `final_tier = "semantic_cache"`, `path = ["semantic_cache"]`, no steps, and
`cache_hit` (similarity, cached query, when, original cost and latency, embedder, plain-English reason). The app
shows a green **FROM SEMANTIC CACHE** banner instead of the graph; the API adds `neuroroute.cache_hit`, and
`/metrics` gains `semantic_cache: {hits, hit_rate, saved_usd}` (the cache appears as its own route). The run log
records `cache_hit`.

## Provider fallback (`components/providers.py`)

Each provider call is retried `MAX_RETRIES` (3) times with exponential backoff on 429, 5xx and timeouts. If it still
fails, `FailoverProvider` sends the call to the other provider (`FAILOVER_ENABLED`, `FAILOVER_ON_ERRORS`, both keys
needed): Groq → Gemini `gemini-3.5-flash`, Gemini → Groq `openai/gpt-oss-120b`. A 429 also puts the provider on a
cool-down (`FAILOVER_COOLDOWN_S`) so following calls go straight to the other one. Configuration errors (missing key,
HTTP 400/401/403/404) are not failed over: they would fail the same way every time and need fixing. The response
records `fallback` ("groq/model → gemini/model: why"), shown in the app's FALLBACK banner. Tested end to end at the
HTTP level in `tests/test_resilience.py` (Groq answers 503 four times, then Gemini answers).

## HTTP API (`api.py`)

OpenAI-compatible: any OpenAI client works by pointing its base URL here. `make api` (or
`uvicorn api:app --port 8000`).

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
r = client.chat.completions.create(model="neuroroute", messages=[{"role": "user", "content": "Capital of Kenya?"}],
                                   extra_body={"neuroroute": {"max_cost_usd": 0.002}})   # optional budget cap
r.choices[0].message.content            # "Nairobi"
r.model_extra["neuroroute"]             # path, final_tier, confidence, cost_usd, latency_ms, escalations, status, ...
```

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model": "neuroroute", "messages": [{"role": "user", "content": "What is the capital of Kenya?"}]}'
```

| Endpoint | Returns |
|---|---|
| `POST /v1/chat/completions` | OpenAI `chat.completion` (id, choices, usage with summed tokens) plus `neuroroute`: status, path, final tier, models used, confidence, threshold, risk, cost, latency, escalations (with plain-English reasons), human review and budget fields, `simulated` |
| `GET /health` | status, mode (mock = simulated), models, limits |
| `GET /metrics` | requests per endpoint and status code; queries per route (final tier: count, average cost, p95 latency) and per path; average cost, average and p95 latency (last 10,000), escalation rate, human-review, budget-limited and timeout counts |

* **Routing:** the last user message is routed; system and earlier messages are accepted but not used (NeuroRoute is a
  single-question router). `model`, `temperature` and other OpenAI fields are accepted and ignored. One image per
  question, as an `image_url` part with a `data:` URL; remote URLs are refused (the server fetches nothing).
* **Limits** (`config.ApiConfig`, env): body ≤ `API_MAX_BODY_BYTES` 1 MB → 413, checked by Content-Length or, for
  chunked uploads, while reading (never more than the limit in memory); ≤ `API_MAX_MESSAGES` 64 and
  ≤ `API_MAX_QUERY_CHARS` 8,000 characters → 400; image ≤ `API_MAX_IMAGE_BYTES` 5 MB → 413; more than
  `API_MAX_CONCURRENT` 8 in flight → 429.
* **Timeout:** `API_TIMEOUT_S` 30 s → 504. The router gets the timeout as its latency cap, so it stops escalating in
  time. A request that still times out keeps its concurrency slot until its worker thread really ends (threads can't
  be killed), so abandoned work can't pile up past the limit.
* **Errors** use OpenAI's shape `{"error": {"message", "type", "param", "code"}}`: 400 `invalid_request_error`,
  413 `request_too_large` / `image_too_large`, 429 `rate_limit_error`, 504 `timeout_error`, 500 `server_error`.
  Streaming (`stream: true`) and `n > 1` are refused with 400.
* Requests are logged to `runs.jsonl` (`API_LOG_REQUESTS`), so they show in the dashboard's Logs tab. `/metrics`
  is in-process and resets on restart.
