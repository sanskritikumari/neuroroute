# NeuroRoute architecture

NeuroRoute answers each query with the cheapest execution graph likely to be right, measures how confident the
answer is, and spends more (a bigger model, retrieval, a verifier, a second opinion) only when confidence is too low
for the query's risk. This page explains how the pieces fit; per-module details are in [REFERENCE.md](REFERENCE.md).

## The loop

```mermaid
flowchart LR
    Q([query + optional image]) --> SC{Semantic cache<br/>hit and low risk?}
    SC -- "yes: $0" --> A
    SC -- no --> E[Estimator<br/>difficulty · risk · needs]
    E --> G[Graph builder<br/>DAG + budget]
    G --> X[Executor<br/>stage by stage]
    X --> C{Confidence ≥<br/>risk threshold?}
    C -- yes --> A([answer + trace])
    C -- "no, or high risk" --> P[Escalation<br/>next rung]
    P -- "same budget, reuse results" --> X
    P -- "top rung, high risk, still unsure" --> H([needs human review])
    A --> L[(logs/runs.jsonl)] --> O[Threshold optimizer]
    O -.-> C
```

| Stage | Module | Input → output |
|---|---|---|
| Reuse | `components/semantic_cache.py` | query → an earlier confident, low-risk answer at $0 (same numbers and key words), or a miss |
| Estimate | `router/estimator.py` | query → difficulty, risk score and category, needs (docs, calculator, image), with its own cost |
| Plan | `router/graph_builder.py`, `router/budget.py` | estimate → DAG of component nodes, acceptance threshold, per-query budget |
| Execute | `executor.py` | graph → node outputs, trace, cost and latency, best candidate answer |
| Score | `confidence.py`, `components/claims.py` | answer + evidence → one 0-1 confidence with every signal's value and weight; RAG answers also get a claim-by-claim check (a contradicted claim caps the confidence) |
| Decide | `escalation.py` | confidence, risk, budget → accept, escalate one rung, or stop |
| Orchestrate | `pipeline.py` | `neuroroute(query)` runs the loop and returns the full result |
| Record | `logger.py`, `router/optimizer.py` | one JSONL record per query; thresholds learned from labelled outcomes |

## 1. Estimator

Two kinds of signal are combined per axis:

* **Heuristics** (free, sub-millisecond): length, maths symbols and number sizes, word-problem cues, multi-step and
  logic cues, multi-hop phrasing, names of entities in the private knowledge base, image references, and risk
  keyword lists per category (medical, legal, financial) with boosts for urgency and personal advice.
* **One small-LLM JSON call** that classifies the query and knows what the private knowledge base covers.

**Difficulty and risk are separate axes.** An easy question can be high-risk (a drug dose) and a hard one low-risk
(a logic puzzle); they drive different decisions. Risk is combined conservatively so one strong signal can't be
averaged away. If the LLM call fails, the heuristics alone are used.

## 2. Graph builder and budget

The estimate decides the **shape** of the graph, not only which model to call:

| Query | Graph |
|---|---|
| easy | `small_llm` |
| exact maths | `calculator → small_llm` |
| private-doc lookup | `rag → small_llm` |
| multi-hop lookup | `rag(2-hop) → small_llm`, or `→ large_llm` when hard |
| hard reasoning | `large_llm` |
| image question | `vision (local OCR) → small_llm` |
| high risk | `[rag →] large_llm → verifier` |
| very high risk | `[rag →] large_llm ‖ second model → verifier` |

Nodes carry dependencies, so independent nodes form a **stage** and run in parallel. The budget gives each query a
maximum cost, latency and number of escalation steps, from its risk tier, scaled by difficulty and capped by
absolute ceilings. **Hard stop rule:** nothing starts that would exceed the budget.

## 3. Executor

* Runs stages in dependency order; a stage's latency is its slowest node.
* **Passes outputs forward:** retrieved chunks, the calculator result and OCR text become evidence for the models;
  the answer becomes the verifier's input; a second model's answer feeds cross-model agreement.
* Checks every node against the remaining budget before it starts and charges actual spend after; on a stop it
  returns the best answer so far and marks the rest `skipped`.
* Never crashes on a component failure: errors are recorded in the trace and the router works around them.

Every component has the same interface:

```python
run(query, context) -> {"answer", "latency_ms", "input_tokens", "output_tokens", "cost_usd", "logprobs", "metadata"}
```

## 4. Confidence

One score in 0-1, a weighted average of the signals that are available (missing ones are dropped and the weights
renormalised):

| Signal | Extra cost | Measures |
|---|---|---|
| verifier | already in the graph | an independent model's verdict on this answer |
| grounding | free | answer tokens found in the retrieved chunks, or agreement with the calculator |
| log-probabilities | free | mean token probability, where the provider returns it |
| cross-model | free | agreement with a second model, if one ran |
| self-reported | free | the model's own stated confidence (low weight) |
| self-consistency | extra calls | the answer re-sampled several times; run **only** when the cheap signals are inconclusive and the budget allows |

"I don't know" answers are capped low so they always escalate.

## 5. Escalation

**Ladder:** `small` → `rag_medium` (retrieval + medium model) → `large` → `multi_verify` (large ‖ medium → verifier).

* **Escalate** when confidence is below the threshold for the query's risk tier (higher risk, higher threshold),
  **or** when the query is high-risk and hasn't reached `multi_verify` yet.
* Low confidence climbs **one** rung; the high-risk rule jumps straight to `multi_verify`.
* **Stop** when confident, when the budget (or the next rung) doesn't fit, at the top rung, or at the step limit.
* Steps share one budget, and results whose inputs didn't change (retrieval, calculator, OCR) are **reused for free**.
* High-risk answers still below the confidence floor are returned with `needs_human_review=True`.
* Every decision is recorded with its reason.

## 6. Logging and learning

Each query appends one record to `logs/runs.jsonl`: estimator scores, the graph, every node's output, cost and
latency, every escalation decision and reason, the final confidence and signals, and correctness when a label is
known. The **threshold optimizer** reads labelled records and nudges each risk tier's threshold: down when cheap
answers were right but escalated anyway, up when confident answers were wrong, weighted by how costly an error is in
that tier, with a capped step size. Learned thresholds go to `data/thresholds.json`.

## Providers, caching and failure handling

All LLM calls go through one choke point (`components/providers.py`):

1. **Disk cache** (`components/llm_cache.py`, SQLite): keyed by model, prompts, temperature, sample id and request
   options. A hit returns the recorded answer **with its original latency and cost**, so reruns are free and
   reproducible.
2. **Retries** with jittered exponential backoff on 429, 5xx and timeouts, honouring `Retry-After`.
3. **Failover:** a rate-limited provider cools down and its calls move to the other provider (Groq ↔ Gemini).
4. **Mock mode** (`components/simulator.py`): deterministic simulated models with realistic accuracy, latency and
   token costs, used when no key is set or `LLM_PROVIDER=mock`. Every simulated result is labelled SIMULATED.

## Interfaces

The dashboard (`app.py`, below) and the OpenAI-compatible HTTP API (`api.py`: `POST /v1/chat/completions`,
`/health`, `/metrics`) call the same pipeline. Both run in Docker (`docker compose up --build`).

## Configuration

Every model, price, threshold, budget, weight and retry setting is in `config.py`, overridable from `.env` (see
`.env.example`). Thresholds tuned on the dev split are stored in `data/tuned.json` and applied only in the mode they
were tuned in.

## Demo app

`app.py` (Streamlit) has three tabs: **Live Router** (examples, the graph as Graphviz, per-node cost and latency,
confidence signals, the ESCALATED banner, running savings vs always-large), **Benchmark** (`results/summary.csv` and
the charts) and **Logs**. Display logic lives in `ui/view.py` without importing Streamlit, so it is unit-tested.
