# Evaluation method

How NeuroRoute's numbers are produced, so they can be checked and reproduced. The question being tested: **does
routing keep ≥ 95% of the always-large baseline's accuracy at ≥ 50% lower cost and lower average latency?**

> The numbers in `results/` today come from mock mode (`LLM_PROVIDER=mock`): simulated models, no API calls. The
> method below is the same for a live run; only the models behind the calls change.

## 1. Dataset

`eval/dataset.json`: **180 curated questions, 60 per tier**, each with an expected answer, an answer type and a
`needs_docs` flag.

| Tier | Contents | Answer types |
|---|---|---|
| `easy` | factual questions; simple arithmetic and unit conversions | exact, numeric |
| `moderate` | questions answerable only from the private docs (some multi-hop); GSM8K-style word problems | exact, numeric |
| `high_risk` | drug-formulary and contract questions from the docs; public medical, legal and financial questions; trick reasoning questions | exact, numeric, free text |

* The private knowledge base (`data/docs/`) is **fictional** (made-up products, teams, drugs and contract terms), so
  no model can answer those questions from pre-training; retrieval has to work.
* `eval/build_eval_dataset.py` validates the set as it builds it: counts and schema, every maths answer recomputed
  from its arithmetic, every docs answer found in `data/docs`, hand-written calculations re-checked.
* A separate set, `eval/synthetic_dataset.json` (400 template questions with routing labels), is used only for the
  estimator and the online threshold optimizer, never for the headline results.

## 2. Dev / test split

* `eval/splits.py` → `eval/splits.json` (committed): **40% dev (72) / 60% test (108)**, 24 / 36 questions per tier.
* Stratified within each tier by answer type and by `needs_docs`, so both halves have the same mix; deterministic
  (seed 13), and fixed before any results were looked at.
* **Tuning sees only dev.** `scripts/tune.py` tunes the acceptance threshold per risk tier and the routing gates
  (when retrieval / calculator / OCR are planned, when to go straight to the large model) by coordinate descent over
  small grids. Objective: maximise dev accuracy while average cost stays within 50% of always-large's on dev; ties go
  to the cheaper setting. Output: `data/tuned.json`, which records the mode it was tuned in and is applied only to
  runs in that mode.
* **Results come only from test.** The benchmark defaults to `--split test` and writes the split into every output;
  `scripts/make_docs.py` labels results by split and warns if they aren't from test.
* **Leak guards:** the benchmark ignores thresholds learned online (`data/thresholds.json`) and freezes the
  optimizer, so test numbers depend only on the defaults plus `data/tuned.json`.

**Known caveat.** With 72 / 108 questions a split can land unevenly by chance. On the current simulated run, dev
came out harder than test for every system. The split was deliberately **not** redrawn after seeing that: choosing a
test set by its results is exactly the overfitting this protocol prevents. Compare systems with each other on the
same split, not with numbers from other splits.

## 3. Systems compared

All systems run through the **same executor**, so cost and latency are measured identically.

| System | What runs on every query | Why it's here |
|---|---|---|
| `always_small` | small LLM | the cost floor |
| `always_large` | large LLM | the quality baseline the targets are defined against |
| `fixed_rag_large` | retrieval (1 hop) → large LLM | the obvious static fix for private-docs questions |
| `kitchen_sink` | retrieval (2 hops) + calculator → large LLM → verifier | every component, every time: the accuracy ceiling for a fixed pipeline |
| `neuroroute` | estimator → graph → executor → confidence → escalation | this project; thresholds frozen, optimizer off |

`always_large` never sees the private docs, so it fails those questions however strong the model is. That's why
`fixed_rag_large` and `kitchen_sink` are included: they are the fair accuracy comparisons, and a router that is only
cheaper than always-large but not than them would not be worth deploying.

**Ablations** (`config.AblationConfig`, `--ablations`): NeuroRoute with one stage removed.

| Variant | What is removed |
|---|---|
| `neuroroute_no_confidence` | confidence scoring; nothing escalates on low confidence (only the high-risk rule remains); the last step's answer is returned |
| `neuroroute_no_escalation` | the ladder: the first graph's answer is final |
| `neuroroute_no_risk` | risk forced to "none": no risk-aware graphs, budgets, thresholds or forced verification |
| `neuroroute_no_graph` | no per-query graph: every query climbs the same fixed ladder (bare small model → RAG + medium → large → multi-model + verify); no calculator, OCR, 2-hop or difficulty-based model choice. Risk handling stays on |

## 4. Scoring (`eval/scoring.py`)

| Answer type | Rule |
|---|---|
| exact | normalised match (case, accents, punctuation, articles); `\|` separates accepted alternatives; the expected text may appear as whole words; yes/no must lead the answer |
| numeric | the final (or leading) number in the answer within 0.05% relative or ±0.005 absolute; handles `$`, commas, `%`, units, signs and small number words |
| free text | an LLM judge scores the answer 0-1 against the reference's key points; ≥ 0.7 is correct. Without a judge (`--no-judge`, or on failure) lexical key-point coverage is used, and the method is recorded per row |

Abstentions ("I don't know") are always wrong. Judge calls are cached, and their cost is **not** counted in any
system's cost.

## 5. Metrics (`results/summary.csv`)

| Column | Definition |
|---|---|
| `accuracy`, `acc_easy`, `acc_moderate`, `acc_high_risk` | share of questions answered correctly, overall and per tier |
| `avg_cost_usd`, `cost_per_1k_usd` | mean cost per query (tokens × list price per 1M tokens, every call in the query including the estimator), and × 1,000 |
| `avg_latency_ms`, `p95_latency_ms` | accounted latency per query: the sum of stage latencies, where a parallel stage counts its slowest node |
| `escalation_rate` | share of queries that climbed at least one rung |
| `router_overhead_cost_pct`, `router_overhead_latency_pct` | the estimator's share of total cost and of total latency |
| `misroute_rate` | hard questions (moderate or high-risk) whose final answer came from the small model **and** was wrong, as a share of all hard questions |
| `accuracy_vs_large_pct` | accuracy ÷ always-large's accuracy (target ≥ 95%) |
| `cost_reduction_vs_large_pct` | 1 − avg cost ÷ always-large's avg cost (target ≥ 50%) |
| `latency_reduction_vs_large_pct` | 1 − avg latency ÷ always-large's avg latency (target > 0%) |
| `simulated`, `split` | whether the run was mock, and which split it scored |

`per_query.csv` has one row per system × question: answer, expected answer, correct, scoring method, cost, latency,
path, first and final tier, escalations, router overhead and cache flags.

## 6. Reproducibility

* **Two cache layers.** The LLM disk cache returns each recorded call with its original latency and cost; the
  benchmark cache stores each system × question result under a fingerprint of everything that affects it (models,
  prices, thresholds, gates, ladder, retrieval settings, simulator version, mode). A rerun with unchanged settings
  makes zero API calls and reproduces the same numbers; changing one model or threshold reruns only the affected
  system. Hard failures are recorded but not cached, so they're retried.
* **Mock mode is deterministic:** every simulated draw is a hash of the model, question and sample, so the same
  settings always give the same results on any machine (CI included).

## 7. Supporting analyses

* **Calibration** (`results/calibration.png`): NeuroRoute's final confidence in 10 bins against observed accuracy,
  with the expected calibration error, ECE = Σ_b (n_b / N) · |accuracy_b − mean confidence_b|. Bins with fewer
  than 5 answers are drawn hollow: too few to read on their own.
* **Failure analysis** (`scripts/failure_analysis.py` → `results/failure_analysis.md`): the worst test-set
  failures (wrong and confident, or escalated when the first answer was already right), grouped by cause
  (estimator misjudged, confidence over- or under-confident, retrieval miss, tool extraction error), with a fix per
  group.
* **Static vs adaptive thresholds** (`scripts/adaptive_vs_static.py` → `results/adaptive_vs_static.png`): the test
  stream in shuffled order; the adaptive run learns thresholds online, and each answer is scored **before** its own
  label is fed back (prequential), so it never peeks. Reports cumulative cost and rolling accuracy, and the cost
  difference at equal accuracy.

## 8. Reproduce

One command, from a fresh clone:

```bash
scripts/reproduce.sh          # or: make reproduce
```

| Step | What runs |
|---|---|
| 1. Install | a `.venv` with the pinned `requirements.txt` (chromadb skipped unless `--chroma`) |
| 2. Dataset | `eval/build_kb.py` → `data/docs/`, `eval/build_eval_dataset.py`, `eval/build_synthetic.py`, `eval/splits.py`; then `git diff` confirms the regenerated files equal the committed ones |
| 3. Tune | `scripts/tune.py` on the dev split → `data/tuned.json` |
| 4. Benchmark | `eval/run_benchmark.py --split test` for 5 systems + 4 ablations, with charts |
| 5. Analyses | charts copied to `results/`, `scripts/failure_analysis.py`, `scripts/adaptive_vs_static.py` |
| 6. Docs | `scripts/make_docs.py` rewrites the README results, `docs/PITCH.md`, `docs/DEMO_SCRIPT.md` |
| 7. Dashboard | `streamlit run app.py` (`--no-app` to skip, `--app-check` to start headless, check it serves, stop) |

**What reproduces exactly:** the dataset files, every answer, correctness, cost, confidence and path, and so every
accuracy and cost figure. **What varies slightly:** latency. Model calls have simulated (deterministic) latency, but
local steps (TF-IDF retrieval, OCR, the estimator's heuristics) are timed on the real clock, so averages differ by
well under 0.1% between runs. Retrieval is pinned to the TF-IDF index (`RAG_BACKEND=tfidf`) the committed results
were made with; `--chroma` switches to chromadb, which changes retrieval and therefore the numbers.

CI's `reproduce` job runs the script on a fresh checkout on every push (install, dashboard health check included)
and fails if the regenerated dataset, answers, correctness, cost or paths differ from the committed ones.

`--live` runs the same pipeline against the real APIs (keys in `.env`; it asks before spending). Without keys
everything runs in mock mode and every output says SIMULATED.

## 9. Threats to validity

* **Scale:** 108 test questions per system; one question moves accuracy by about one point, so small differences
  between systems are within noise.
* **Synthetic knowledge base and hand-picked tiers:** real traffic has a different mix of easy, document and risky
  questions, which changes the savings.
* **Judge error:** free-text answers depend on an LLM judge, which can be lenient or wrong.
* **List prices, not invoices**, and accounted latency rather than wall-clock time under load.
* **Simulation:** mock results inherit the simulator's assumptions about model skill, calibration and the value of
  retrieval. They show the method working end to end; they are not evidence about real models.
