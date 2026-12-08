# What learns, and how

Four things in NeuroRoute are fitted to data rather than written by hand. Two learn **offline** on the dev split
(they never see a test question); two learn **online** from labelled traffic.

| | When | Learns | From | Module |
|---|---|---|---|---|
| Tuned thresholds and gates | offline, dev | acceptance thresholds per risk tier, estimator gates | dev-split benchmark runs | `scripts/tune.py` → `data/tuned.json` |
| Learned router | offline, dev | which rung to start on | every rung run on every dev question | `router/learned.py` → `data/learned_router.json` |
| Threshold optimizer | online | when to stop: the confidence each risk tier needs | labelled runs in `logs/runs.jsonl` | `router/optimizer.py` |
| Contextual bandit | online | where to start, per query | labelled runs, one at a time | `router/bandit.py` |

## The learned router

The rule-based graph builder maps the estimate to a starting graph with hand-written rules. The learned router
replaces that one decision with one logistic regression per rung, each predicting "this rung answers correctly" from:

* the estimator's scores (difficulty, risk and its category, the retrieval / calculator / vision probabilities);
* simple facts about the text (length, numbers, knowledge-base entity mentions);
* the rung the rules would pick, so the model learns *when to depart from the rules*.

It picks `argmax p_t(x) − λ · cost_t / cost_max`. λ is chosen by 5-fold cross-validation on dev: the most
accurate λ whose dev cost is no higher than the rule-based router's. The two are therefore compared at the same
budget.

```bash
python scripts/train_learned_router.py --mock      # outcomes → fit on dev → data/learned_router.json + test curve
```

Two systems use it: `learned_router` (its rung's answer is final) and `neuroroute_learned` (its rung is the first
attempt, then NeuroRoute's escalation as usual). The Pareto chart draws both, plus the one-shot learned router's
whole cost / accuracy curve as λ varies.

**Result so far (simulated):** the hand-written rules still win. With 72 dev questions the learned model does not
beat them, one shot or with escalation: one shot 82.4% at $0.483 / 1k, with escalation 93.5% at $1.62 / 1k, against 96.3% at $1.33 / 1k for the rules (`results/summary.csv`, SIMULATED). That is the expected outcome for this little data,
and the reason the bandit below learns from traffic instead.

## The contextual bandit

`BanditRouter` keeps one ridge-regression model per rung (disjoint LinUCB, or linear Thompson sampling with
`algo="ts"`). Its context is the same features as the learned router; its reward is
`correct − μ · cost / cost_max` (μ = 0.2 by default).

```python
from router.bandit import BanditRouter
nr.bandit = BanditRouter(feature_names, cost_per_rung)   # picks the first rung for every query
nr.run(query, gold=answer)                                 # labelled runs update it with the first attempt's outcome
nr.bandit.save()                                           # plain JSON: A and b per rung
```

**Regret.** `scripts/bandit_regret.py` replays streams of 2,000 queries drawn from the outcome table, where every
rung's result for every question is known, so the best rung per query, and the regret, are exact. Policies:
LinUCB, Thompson sampling, ε-greedy without context, random, the rule-based router's first rung, the offline
learned router, and the best single rung chosen with hindsight.

<!-- bandit:start -->
![Contextual bandit regret](../results/bandit_regret.png)

Over 30 streams of 2,000 queries (drawn from 360 questions), reward = correct − 0.2 × relative cost:

| Policy | Cumulative regret | Regret per query, last quarter |
|---|---|---|
| best fixed rung (hindsight) | 287.3 | 0.145 |
| learned router (offline) | 304.2 | 0.156 |
| LinUCB | 318.4 | 0.154 |
| Thompson sampling | 332.1 | 0.156 |
| ε-greedy (no context) | 340.2 | 0.162 |
| random | 442.2 | 0.220 |
| rule-based router | 557.9 | 0.276 |

The best learning policy, **LinUCB**, settles at 0.154 regret per query, above the best fixed rung chosen with hindsight (0.145). In this simulator the context explains little beyond what one good fixed rung already gets right, so learning where to start has little to add; whether it helps on real traffic is what a live run would show. The rule-based router's line counts only its first rung: it starts cheap on purpose and relies on escalation, which this replay does not score.

> ⚠️ **SIMULATED** outcomes (mock models).
<!-- bandit:end -->

Reading it (simulated): LinUCB learns (its regret per query falls as it sees more) and ends below ε-greedy,
Thompson sampling, random and the rule-based first rung. It does **not** beat the best fixed rung chosen with
hindsight: in this simulator the features explain little beyond what one good rung already gets right. The
rule-based router's line counts only its first rung: it starts cheap on purpose and relies on escalation, which
the replay does not score. Numbers: the table above.

## The threshold optimizer

Unchanged from earlier steps: it moves each risk tier's acceptance threshold so that answers accepted at that
confidence are right at the target rate, from labelled runs in the log. `scripts/adaptive_vs_static.py` compares
it with fixed thresholds on the same shuffled stream (`results/adaptive_vs_static.png`).
