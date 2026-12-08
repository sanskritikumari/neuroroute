# Benchmarks

Every benchmark number in this repository comes from `eval/run_benchmark.py`, run in one of two modes:

* **mock** (`LLM_PROVIDER=mock`): deterministic simulated models. Free, reproducible, and **SIMULATED**: the
  simulator decides who answers correctly, from probabilities in `config.MockConfig`. Everything committed in
  `results/` is mock.
* **live**: Groq and Gemini, with API keys. The same commands; every document is regenerated from the new numbers.

## Own dataset: dev / test split

`eval/dataset.json`: 180 questions over an invented company knowledge base (`data/docs`), so no model can answer
from memory. 60 per tier: easy, moderate, high-risk. `eval/splits.json` splits them 40 / 60 per tier, seeded:

* **dev** (72): everything that is tuned is tuned here: thresholds and gates (`scripts/tune.py`), per-tier costs
  (`scripts/tier_costs.py`), the learned router (`scripts/train_learned_router.py`);
* **test** (108): only ever reported. The README's results, headline claim and ablations are test-split numbers.

```bash
make tune                 # dev only: tuned.json, tier_costs.json, learned_router.json
make benchmark            # test split: 5 baselines + NeuroRoute + 2 learned routers + 4 ablations, charts, README
```

Systems: always-small, always-large, fixed RAG + large, the kitchen sink (retrieval + calculator + large + verifier
on every query), NeuroRoute, the learned router one-shot and with escalation, and four ablations (no confidence
check, no escalation, no risk estimator, no graph builder). `eval/baselines.py` defines each.

## Public subsets

`eval/public.py` builds fixed, seeded subsets of public datasets, benchmarked separately from the own test split:

| Subset | Source (licence) | n | Tier | Scored as |
|---|---|---|---|---|
| gsm8k | GSM8K test, openai/grade-school-math (MIT) | 60 | moderate | the number after `####` |
| nq_open | Natural Questions open dev (CC BY-SA 3.0 data) | 60 | easy | any listed answer |
| pubmedqa | PubMedQA expert-labelled, with its abstract as context (MIT) | 60 | high-risk | yes / no / maybe |
| triviaqa | TriviaQA (Apache 2.0), only if you add the file | 60 | easy | any alias |

TriviaQA's download hosts were not reachable where this was built; Natural Questions (open) stands in as the
open-domain trivia set. To add TriviaQA: put a TriviaQA JSON (with a `"Data"` list, e.g. `unfiltered-web-dev.json`)
in `eval/public/raw/` and run `python eval/public.py`.

```bash
python eval/public.py --download          # fetch from GitHub, rebuild eval/public/*.jsonl (committed)
python eval/run_benchmark.py --public --systems always_small,always_large,fixed_rag_large,kitchen_sink,neuroroute,learned_router,neuroroute_learned
#   -> results/public_summary.csv, results/public_by_source.csv, and the table below
```

In mock mode the simulator answers public questions from its reference pool like the own ones (their wrong answers
are drawn only from the same source, so adding them changes nothing for the own dataset). Those numbers are
SIMULATED; the subsets matter for live runs, where they are real questions with known answers.

<!-- public:start -->
| System | GSM8K (maths) (n = 60) | Natural Questions (trivia) (n = 60) | PubMedQA (medical) (n = 60) |
|---|---|---|---|
| Always small | 41.7% · $0.027 | 96.7% · $0.024 | 50.0% · $0.049 |
| Always large | 80.0% · $2.49 | 96.7% · $2.45 | 73.3% · $2.92 |
| Fixed RAG + large | 80.0% · $2.66 | 96.7% · $2.48 | 73.3% · $3.11 |
| Kitchen sink (RAG + calc + large + verifier) | 80.0% · $2.77 | 96.7% · $2.60 | 73.3% · $3.34 |
| **NeuroRoute** | 85.0% · $0.631 | 100.0% · $0.210 | 86.7% · $4.11 |
| Learned router (one shot) | 80.0% · $1.31 | 98.3% · $0.160 | 63.3% · $0.449 |
| Learned router + escalation | 80.0% · $1.66 | 98.3% · $0.239 | 88.3% · $4.70 |

Each cell: accuracy · cost per 1,000 queries.

> ⚠️ **SIMULATED**: mock models answered these real public questions; the simulator's accuracy assumptions decide who gets them right. Run with API keys for real numbers.
<!-- public:end -->

## Regression gate

`scripts/regression_check.py` compares a fresh benchmark with `results/baseline_summary.csv` and fails when
NeuroRoute's accuracy drops by more than 5 %, or its average cost per query rises by more than 5 %, relative to the
baseline. It refuses (exit 2) to compare different experiments: another split, another question count, simulated
vs live. CI runs it on every push (`.github/workflows/ci.yml`, job `regression`).

```bash
make regression                                       # fresh simulated benchmark on test + the check
python scripts/regression_check.py --systems all      # gate every system in the baseline
python scripts/regression_check.py --update           # accept intended changes, then commit the baseline
```

## Other evaluations

| Script | Output | What it measures |
|---|---|---|
| `eval/tier_outcomes.py` | `results/tier_outcomes.csv` | every rung run once on every question: training data for the learned router, rewards for the bandit |
| `scripts/bandit_regret.py` | `results/bandit_regret.png`, `.csv`, `.json` | regret of the contextual bandit and baselines ([learning.md](learning.md)) |
| `scripts/claims_eval.py` | `results/claims_eval.json` | claim-level verification vs whole-answer grounding ([claims.md](claims.md)); no models, so real |
| `scripts/adaptive_vs_static.py` | `results/adaptive_vs_static.png` | online threshold learning vs fixed thresholds |
| `scripts/failure_analysis.py` | `results/failure_analysis.md` | the worst misroutes, with a fix per cause |
| `scripts/projection.py` | stdout | cost per 1,000 queries and monthly savings at an assumed query mix |

Metric definitions and threats to validity: [evaluation_method.md](evaluation_method.md).
