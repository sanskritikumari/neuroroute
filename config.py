"""NeuroRoute configuration: the single place for every tunable value.

API keys come from the environment (``.env`` is loaded automatically). Model
names, per-token prices, timeouts, retries, thresholds and budgets are defined
here with sensible defaults, and any of them can be overridden with an
environment variable of the same name (shown next to each field).

Prices are USD per 1M tokens from the providers' public pricing pages
(checked December 2026). Re-check them before quoting cost figures.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

Provider = Literal["groq", "gemini", "mock"]
ROOT = Path(__file__).resolve().parent


def _env(name: str, default):
    """Read an env var, cast to the default's type."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return type(default)(raw)


# --------------------------------------------------------------------- models
@dataclass(frozen=True)
class ModelSpec:
    """One LLM the system can call, with its prices and call policy."""

    role: str
    provider: Provider
    model: str
    input_usd_per_m: float      # USD per 1M input tokens
    output_usd_per_m: float     # USD per 1M output tokens (incl. reasoning / thinking tokens)
    max_output_tokens: int = 512
    temperature: float = 0.0
    timeout_s: float = 30.0
    request_logprobs: bool = False


def _spec(role: str, provider: str, model: str, usd_in: float, usd_out: float, timeout: float,
          logprobs: bool = False) -> ModelSpec:
    p = f"{role.upper()}_"
    return ModelSpec(
        role=role,
        provider=_env(p + "PROVIDER", provider),            # e.g. SMALL_PROVIDER=gemini
        model=_env(p + "MODEL", model),                     # e.g. SMALL_MODEL=gemini-2.5-flash-lite
        input_usd_per_m=_env(p + "INPUT_USD_PER_M", usd_in),
        output_usd_per_m=_env(p + "OUTPUT_USD_PER_M", usd_out),
        max_output_tokens=_env(p + "MAX_OUTPUT_TOKENS", 512),
        temperature=_env(p + "TEMPERATURE", 0.0),
        timeout_s=_env(p + "TIMEOUT_S", timeout),
        request_logprobs=_env(p + "LOGPROBS", logprobs),
    )


# ---------------------------------------------------------------- thresholds
@dataclass
class Thresholds:
    # calibrated confidence needed to accept an answer, per risk tier
    accept: dict = field(default_factory=lambda: {
        "low": _env("ACCEPT_LOW", 0.70), "medium": _env("ACCEPT_MEDIUM", 0.78), "high": _env("ACCEPT_HIGH", 0.88)})
    # estimator probability to plan a component up front / to add it during escalation
    plan_component: float = _env("PLAN_COMPONENT_P", 0.50)
    escalate_component: float = _env("ESCALATE_COMPONENT_P", 0.15)
    # estimated difficulty at or above which routing starts on the large model
    large_model_difficulty: float = _env("LARGE_MODEL_DIFFICULTY", 0.55)
    # verifier score at or above which an answer counts as verified
    verifier_pass: float = _env("VERIFIER_PASS", 0.70)
    # high-risk answers below this confidence are withheld and flagged for human review
    # retrieval similarity below which chunks are treated as irrelevant
    rag_min_similarity: float = _env("RAG_MIN_SIMILARITY", 0.20)
    max_escalations: int = _env("MAX_ESCALATIONS", 4)


@dataclass
class Budgets:
    """Per-query budget policy (router/budget.py). Base limits per risk tier are scaled up
    with difficulty, never below what the planned graph needs, never above the absolute caps."""

    max_latency_ms: dict = field(default_factory=lambda: {
        "low": _env("BUDGET_MS_LOW", 5000.0), "medium": _env("BUDGET_MS_MEDIUM", 10000.0),
        "high": _env("BUDGET_MS_HIGH", 20000.0)})
    max_cost_usd: dict = field(default_factory=lambda: {
        "low": _env("BUDGET_USD_LOW", 0.003), "medium": _env("BUDGET_USD_MEDIUM", 0.008),
        "high": _env("BUDGET_USD_HIGH", 0.025)})
    max_escalation_steps: dict = field(default_factory=lambda: {
        "low": _env("BUDGET_STEPS_LOW", 1), "medium": _env("BUDGET_STEPS_MEDIUM", 2),
        "high": _env("BUDGET_STEPS_HIGH", 3)})
    # multiplier = 1 + scale * difficulty  (harder queries get more room)
    difficulty_cost_scale: float = _env("BUDGET_DIFFICULTY_COST_SCALE", 1.5)
    difficulty_latency_scale: float = _env("BUDGET_DIFFICULTY_LATENCY_SCALE", 1.0)
    hard_query_extra_step_at: float = _env("BUDGET_EXTRA_STEP_DIFFICULTY", 0.6)   # +1 escalation step above this
    # the budget always covers the planned graph plus this much headroom for escalation
    plan_headroom: float = _env("BUDGET_PLAN_HEADROOM", 1.5)
    # hard stop rule: no query may ever exceed these, whatever its risk or difficulty
    absolute_max_cost_usd: float = _env("BUDGET_ABSOLUTE_MAX_USD", 0.05)
    absolute_max_latency_ms: float = _env("BUDGET_ABSOLUTE_MAX_MS", 30000.0)
    absolute_max_escalation_steps: int = _env("BUDGET_ABSOLUTE_MAX_STEPS", 4)
    # planning estimates per LLM role (refine from logged runs)
    expected_ms: dict = field(default_factory=lambda: {
        "small": _env("EXPECTED_MS_SMALL", 450.0), "medium": _env("EXPECTED_MS_MEDIUM", 900.0),
        "large": _env("EXPECTED_MS_LARGE", 2200.0),
        "verifier": _env("EXPECTED_MS_VERIFIER", 900.0), "extractor": _env("EXPECTED_MS_EXTRACTOR", 400.0),
        "estimator": _env("EXPECTED_MS_ESTIMATOR", 400.0)})
    expected_output_tokens: dict = field(default_factory=lambda: {
        "small": 150, "medium": 250, "large": 400, "verifier": 200, "extractor": 80, "estimator": 150})
    base_prompt_tokens: int = 250            # system prompt + question
    tokens_per_chunk: int = 220              # each retrieved chunk added to the prompt
    # logged averages per ladder tier, written by scripts/tier_costs.py from logged runs:
    # {tier: {"first": {"cost_usd", "latency_ms", "n"}, "escalation": {...}}}. Used to estimate the next attempt
    # before it runs (router/budget.expected_attempt); a tier with fewer than tier_costs_min_n logged attempts
    # falls back to the graph's planning estimate
    tier_costs_file: Path = field(default_factory=lambda: Path(_env("TIER_COSTS_FILE", str(ROOT / "data" / "tier_costs.json"))))
    tier_costs: dict = field(default_factory=dict)
    tier_costs_min_n: int = _env("TIER_COSTS_MIN_N", 3)


@dataclass
class GraphConfig:
    """Router/graph_builder.py: when each node type is added."""

    risk_tier_high: float = _env("RISK_TIER_HIGH", 0.6)          # risk >= this -> "high" tier
    risk_tier_medium: float = _env("RISK_TIER_MEDIUM", 0.3)      # risk >= this -> "medium" tier
    verify_risk: float = _env("GRAPH_VERIFY_RISK", 0.6)           # add a verifier node at or above this risk
    second_model_risk: float = _env("GRAPH_SECOND_MODEL_RISK", 0.85)  # add an independent second answer
    large_for_risk: float = _env("GRAPH_LARGE_FOR_RISK", 0.6)     # high-risk answers come from the large model
    rag_large_difficulty: float = _env("GRAPH_RAG_LARGE_DIFFICULTY", 0.4)  # retrieval + this hard -> large model
    multihop_difficulty: float = _env("GRAPH_MULTIHOP_DIFFICULTY", 0.35)   # retrieval + this hard -> 2-hop rag
    # vision = local OCR (components/ocr.py); on whenever the tesseract binary is installed
    vision_available: bool = field(default_factory=lambda: _env("VISION_AVAILABLE", shutil.which("tesseract") is not None))


@dataclass
class RetryPolicy:
    """components/providers.post_json: exponential backoff with jitter on 429, every 5xx, 408/409/425,
    timeouts and network errors. Wait n = min(backoff_max_s, backoff_s x 2^(n-1)), jittered to 50-100% so
    parallel workers don't retry in lockstep; a Retry-After header (seconds or HTTP date) is honoured as a floor,
    up to retry_after_max_s. Other 4xx are never retried."""

    max_retries: int = _env("MAX_RETRIES", 3)            # retries after the first attempt
    backoff_s: float = _env("BACKOFF_S", 1.0)             # first wait, doubles each retry
    backoff_max_s: float = _env("BACKOFF_MAX_S", 20.0)
    retry_after_max_s: float = _env("RETRY_AFTER_MAX_S", 60.0)   # cap on a provider's Retry-After
    jitter: bool = _env("BACKOFF_JITTER", True)
    retry_statuses: tuple = (408, 409, 425, 429)          # plus every 5xx


@dataclass
class RAGConfig:
    docs_dir: Path = ROOT / "data" / "docs"
    chroma_dir: Path = ROOT / "data" / "chroma"
    collection: str = _env("RAG_COLLECTION", "neuroroute_docs")
    # auto: chromadb if installed, else TF-IDF | tfidf: always the deterministic TF-IDF index (how the committed
    # results were produced) | chroma: chromadb or fail
    backend: str = _env("RAG_BACKEND", "auto")
    top_k: int = _env("RAG_TOP_K", 3)
    chunk_chars: int = _env("RAG_CHUNK_CHARS", 800)
    chunk_overlap: int = _env("RAG_CHUNK_OVERLAP", 120)
    # one-line description of the private knowledge base, shown to the estimator LLM
    kb_description: str = _env("RAG_KB_DESCRIPTION",
                               "internal docs of Helix Systems: its subscription products (Helix Atlas, Nimbus, Quill, "
                               "Orbit, ... incl. Pro/Max editions: prices, refund windows, SLAs, owning teams), its "
                               "engineering teams (leads, cities), the Helix master services agreement (MSA) policy "
                               "sections, and the Varonex clinical drug formulary (doses, interactions)")


# ------------------------------------------------------------------- config
@dataclass
class EstimatorConfig:
    """Router/estimator.py: how heuristic and LLM scores are combined."""

    # "always" | "when_uncertain" (skip the LLM when the rules are clear-cut) | "never"
    call_llm: str = _env("ESTIMATOR_CALL_LLM", "always")
    # weight of the LLM's opinion in the combined score (1 - weight goes to the heuristics)
    llm_weight_difficulty: float = _env("ESTIMATOR_LLM_WEIGHT_DIFFICULTY", 0.6)
    llm_weight_risk: float = _env("ESTIMATOR_LLM_WEIGHT_RISK", 0.5)
    llm_weight_retrieval: float = _env("ESTIMATOR_LLM_WEIGHT_RETRIEVAL", 0.5)
    llm_weight_tool: float = _env("ESTIMATOR_LLM_WEIGHT_TOOL", 0.4)
    llm_weight_vision: float = _env("ESTIMATOR_LLM_WEIGHT_VISION", 0.4)
    # combined probability at which a needs_* flag becomes True
    flag_threshold: float = _env("ESTIMATOR_FLAG_THRESHOLD", 0.5)
    # heuristic probability so strong that it sets the flag on its own (e.g. explicit 3-digit arithmetic)
    heuristic_override: float = _env("ESTIMATOR_HEURISTIC_OVERRIDE", 0.9)
    # risk is combined conservatively: never more than this below the higher of the two opinions
    risk_max_discount: float = _env("ESTIMATOR_RISK_MAX_DISCOUNT", 0.15)
    # below this combined risk the category is reported as "none"
    risk_none_below: float = _env("ESTIMATOR_RISK_NONE_BELOW", 0.25)
    # "uncertain" band for when_uncertain mode: heuristic scores inside it trigger the LLM call
    uncertain_low: float = _env("ESTIMATOR_UNCERTAIN_LOW", 0.3)
    uncertain_high: float = _env("ESTIMATOR_UNCERTAIN_HIGH", 0.7)


@dataclass
class ConfidenceConfig:
    """confidence.py: signal weights and when to pay for self-consistency."""

    # weighted average over the signals that are available (missing ones are dropped and the rest renormalised)
    weights: dict = field(default_factory=lambda: {
        # defaults sum to 1.0
        "self_consistency": _env("CONF_W_SELF_CONSISTENCY", 0.30),
        "verifier": _env("CONF_W_VERIFIER", 0.25),
        "grounding": _env("CONF_W_GROUNDING", 0.20),
        "logprob": _env("CONF_W_LOGPROB", 0.10),
        "cross_model": _env("CONF_W_CROSS_MODEL", 0.10),     # free: agreement with a second opinion
        "self_reported": _env("CONF_W_SELF_REPORTED", 0.05),  # free but unreliable, so kept small
    })
    # self-consistency: "auto" (only when cheap signals are inconclusive) | "always" | "never"
    self_consistency_mode: str = _env("CONF_SELF_CONSISTENCY", "auto")
    n_samples: int = _env("CONF_N_SAMPLES", 3)
    sample_temperature: float = _env("CONF_SAMPLE_TEMPERATURE", 0.7)
    short_answer_max_words: int = _env("CONF_SHORT_ANSWER_WORDS", 8)   # <= this: exact match; longer: embeddings
    embedding_floor: float = _env("CONF_EMBEDDING_FLOOR", 0.5)          # cosine at/below this counts as 0 agreement
    embedding_backend: str = _env("CONF_EMBEDDING_BACKEND", "auto")     # auto | chroma | tfidf
    # cheap signals are "conclusive" when they carry enough weight, agree, and land outside the uncertain band
    # share of total weight the cheap signals must carry. 0.15 = logprobs + self-report together are enough for an
    # easy answer when they agree and are confident; self-report alone is not
    min_cheap_weight: float = _env("CONF_MIN_CHEAP_WEIGHT", 0.15)
    uncertain_low: float = _env("CONF_UNCERTAIN_LOW", 0.40)
    uncertain_high: float = _env("CONF_UNCERTAIN_HIGH", 0.80)
    max_signal_spread: float = _env("CONF_MAX_SIGNAL_SPREAD", 0.50)
    # answers that are an abstention ("I don't know") are capped at this score
    abstention_cap: float = _env("CONF_ABSTENTION_CAP", 0.20)
    no_signal_score: float = _env("CONF_NO_SIGNAL_SCORE", 0.30)
    # claim-level verification of answers built on retrieved documents (components/claims.py)
    claim_check: bool = _env("CONF_CLAIM_CHECK", True)
    claim_llm: bool = _env("CONF_CLAIM_LLM", False)                    # live mode: recheck unconfirmed claims once
    claim_contradicted_cap: float = _env("CONF_CLAIM_CONTRADICTED_CAP", 0.35)   # a claim the sources contradict


@dataclass
class EscalationConfig:
    """escalation.py: the ladder and when to climb it."""

    # tiers, cheapest first: small -> RAG + medium -> large -> multi-model + verification
    ladder: tuple = ("small", "rag_medium", "large", "multi_verify")
    # high-risk queries climb to at least this tier even when confident
    escalate_high_risk_always: bool = _env("ESCALATE_HIGH_RISK_ALWAYS", True)
    high_risk_min_tier: str = _env("HIGH_RISK_MIN_TIER", "multi_verify")
    # plan high-risk queries straight at high_risk_min_tier instead of a lower first step: the rule above
    # escalates them there whatever the first step's confidence, so that step (and its verifier) is wasted time
    high_risk_direct: bool = _env("HIGH_RISK_DIRECT", True)
    # human-review exit: when no attempt reaches the risk tier's threshold and risk >= this gate, the answer is not
    # returned as final; status = "needs_human_review" (default: the high-risk tier's cut-off, graph.risk_tier_high)
    risk_gate: float = _env("REVIEW_RISK_GATE", 0.6)
    # on escalation, add RAG when the estimator gives retrieval at least this probability
    rag_min_p: float = _env("ESCALATION_RAG_MIN_P", 0.15)
    # final answer: the highest-confidence step ("best") or simply the last step ("last")
    final_answer: str = _env("ESCALATION_FINAL_ANSWER", "best")


@dataclass
class ScoringConfig:
    """eval/scoring.py"""

    numeric_rel_tol: float = _env("SCORE_NUMERIC_REL_TOL", 0.0005)  # 0.05 % relative tolerance
    numeric_abs_tol: float = _env("SCORE_NUMERIC_ABS_TOL", 0.005)   # absorbs rounding to 2 decimals
    judge_pass: float = _env("SCORE_JUDGE_PASS", 0.7)               # LLM-judge score counted as correct
    keypoint_pass: float = _env("SCORE_KEYPOINT_PASS", 0.6)         # fallback: share of key points covered


@dataclass
class OptimizerConfig:
    """router/optimizer.py: learn the per-risk acceptance (escalation) thresholds from labelled runs."""

    # load thresholds learned online (data/thresholds.json) at startup; the benchmark turns this off so test
    # numbers depend only on defaults + dev-split tuning (data/tuned.json)
    load_learned: bool = field(default_factory=lambda: _env("OPTIMIZER_LOAD_LEARNED", True))

    enabled: bool = _env("OPTIMIZER_ENABLED", True)
    every_n: int = _env("OPTIMIZER_EVERY_N", 20)               # update after every N new labelled queries
    window: int = _env("OPTIMIZER_WINDOW", 200)                # use the most recent W labelled queries
    min_samples: int = _env("OPTIMIZER_MIN_SAMPLES", 8)        # per risk tier, else leave that tier unchanged
    learning_rate: float = _env("OPTIMIZER_LEARNING_RATE", 0.5)  # move this fraction of the way to the best value
    max_step: float = _env("OPTIMIZER_MAX_STEP", 0.05)         # never move a threshold more than this per update
    # relative cost of a wrong accepted answer vs one unnecessary escalation (= 1), per risk tier
    error_cost: dict = field(default_factory=lambda: {
        "low": _env("OPTIMIZER_ERROR_COST_LOW", 3.0), "medium": _env("OPTIMIZER_ERROR_COST_MEDIUM", 6.0),
        "high": _env("OPTIMIZER_ERROR_COST_HIGH", 20.0)})
    escalation_cost: float = _env("OPTIMIZER_ESCALATION_COST", 1.0)
    bounds: dict = field(default_factory=lambda: {"low": (0.50, 0.95), "medium": (0.55, 0.97), "high": (0.70, 0.99)})
    thresholds_file: Path = field(default_factory=lambda: Path(
        _env("OPTIMIZER_THRESHOLDS_FILE", str(ROOT / "data" / "thresholds.json"))))
    history_file: Path = field(default_factory=lambda: Path(
        _env("OPTIMIZER_HISTORY_FILE", str(ROOT / "logs" / "thresholds_history.jsonl"))))


@dataclass
class LLMCacheConfig:
    """components/llm_cache.py: every LLM call cached on disk by (model, prompt, temperature, sample_id, options).
    A hit returns the recorded reply with its original latency and cost. Clear it with
    ``python -c "from config import CONFIG; from components.llm_cache import cache_for; cache_for(CONFIG).clear()"``
    or by deleting the file."""

    enabled: bool = field(default_factory=lambda: _env("LLM_CACHE", True))
    path: Path = field(default_factory=lambda: Path(_env("LLM_CACHE_PATH", str(ROOT / "cache" / "llm_calls.sqlite"))))


@dataclass
class MockConfig:
    """LLM_PROVIDER=mock: the deterministic simulator in components/simulator.py (no API calls, no keys).

    For questions with a reference answer (eval/dataset.json, eval/synthetic_dataset.json, the demo queries) each
    model answers correctly with probability p, drawn deterministically per (model, question):
        p = skill[role] + tier_shift[tier]                 general questions
        p = grounded[role]  if the answer is in the context (retrieved chunks / OCR), else no_docs   private-docs
        p = calc_given      if a calculator result matching the answer is in the context, else math_no_tool[role]
    Extra context only ever raises p. Wrong answers are plausible (a nearby number, the other yes/no, another
    entity) or an abstention. Other questions fall back to the rule-based mock in components/mock_llm.py.
    Latency = base_ms + ms_per_token x output tokens (visible + hidden reasoning), with +-jitter; cost = tokens x
    the configured prices. All results are labelled SIMULATED wherever they are shown."""

    skill: dict = field(default_factory=lambda: {"small": 0.62, "medium": 0.76, "large": 0.88, "verifier": 0.88})
    tier_shift: dict = field(default_factory=lambda: {"easy": 0.30, "moderate": 0.0, "high_risk": -0.12})
    grounded: dict = field(default_factory=lambda: {"small": 0.84, "medium": 0.92, "large": 0.96})
    no_docs: float = 0.04                      # a private-docs question without retrieval: models can't know it
    calc_given: float = 0.97
    math_no_tool: dict = field(default_factory=lambda: {"small": 0.45, "medium": 0.70, "large": 0.84})
    max_p: float = 0.98
    abstain_when_wrong: dict = field(default_factory=lambda: {"small": 0.15, "medium": 0.35, "large": 0.55})
    conf_correct: tuple = (0.78, 0.97)         # self-reported confidence range when right
    conf_wrong: dict = field(default_factory=lambda: {"small": (0.60, 0.92), "medium": (0.50, 0.85),
                                                      "large": (0.40, 0.75)})   # small is the over-confident one
    base_ms: dict = field(default_factory=lambda: {"small": 140.0, "estimator": 140.0, "extractor": 120.0,
                                                   "medium": 380.0, "verifier": 400.0, "judge": 400.0, "large": 900.0})
    ms_per_token: dict = field(default_factory=lambda: {"small": 0.6, "estimator": 0.6, "extractor": 0.6, "medium": 1.4,
                                                        "verifier": 1.4, "judge": 1.4, "large": 4.0})
    reasoning_tokens: dict = field(default_factory=lambda: {"small": 40, "estimator": 30, "extractor": 30, "medium": 120,
                                                            "verifier": 110, "judge": 110, "large": 240})
    jitter: float = 0.12                       # +-12% latency / reasoning-token jitter, deterministic per prompt


@dataclass
class FailoverConfig:
    """components/providers.py: what to do when a provider is rate-limited, down or too slow.

    On HTTP 429 the call fails fast (no backoff sleep), the provider is put on cool-down for
    max(Retry-After, cooldown_s), and the call goes to the other provider's fallback model. While a provider is
    cooling down, its calls go straight to the fallback. With on_errors, timeouts / 5xx / network errors that are
    still failing after the normal retries also fail over. Needs the other provider's API key."""

    enabled: bool = field(default_factory=lambda: _env("FAILOVER_ENABLED", True))
    on_errors: bool = field(default_factory=lambda: _env("FAILOVER_ON_ERRORS", True))
    cooldown_s: float = field(default_factory=lambda: _env("FAILOVER_COOLDOWN_S", 60.0))
    # primary provider -> (fallback provider, model, input $/M, output $/M). Groq's fallback is the Gemini model the
    # system already uses (reliable, pricier); point FALLBACK_FOR_GROQ_MODEL at a cheaper Gemini model if you have one.
    fallback: dict = field(default_factory=lambda: {
        "groq": ("gemini", _env("FALLBACK_FOR_GROQ_MODEL", "gemini-3.5-flash"),
                 _env("FALLBACK_FOR_GROQ_INPUT_USD_PER_M", 1.50), _env("FALLBACK_FOR_GROQ_OUTPUT_USD_PER_M", 9.00)),
        "gemini": ("groq", _env("FALLBACK_FOR_GEMINI_MODEL", "openai/gpt-oss-120b"),
                   _env("FALLBACK_FOR_GEMINI_INPUT_USD_PER_M", 0.15), _env("FALLBACK_FOR_GEMINI_OUTPUT_USD_PER_M", 0.60)),
    })


@dataclass
class DemoConfig:
    """app.py demo mode: replay recorded answers for the demo queries when the live API fails."""

    # DEMO_MODE=1: the six demo questions fall back to their recorded answers when the network or the API fails
    # (dashboard and HTTP API), shown with a "cached" badge. Off by default; the dashboard's sidebar can still toggle it.
    enabled: bool = field(default_factory=lambda: _env("DEMO_MODE", False))
    # before a live demo question, a TCP probe of the providers (or the HTTPS proxy): offline means the recorded
    # answer at once instead of waiting out the deadline
    probe_timeout_s: float = field(default_factory=lambda: _env("DEMO_PROBE_TIMEOUT_S", 2.0))
    cache_dir: Path = field(default_factory=lambda: Path(_env("DEMO_CACHE_DIR", str(ROOT / "data" / "demo" / "cache"))))
    deadline_s: float = field(default_factory=lambda: _env("DEMO_DEADLINE_S", 25.0))   # give up on live after this
    # the live graph: simulated runs finish instantly, so the app replays their node events at a fraction of their
    # simulated latency (each node at most animate_max_node_s, the whole run at most animate_max_s) so you can watch
    # pending → running → done. Live runs are drawn as they happen, never slowed down.
    animate: bool = field(default_factory=lambda: _env("DEMO_ANIMATE", True))
    animate_speed: float = field(default_factory=lambda: _env("DEMO_ANIMATE_SPEED", 0.5))
    animate_max_node_s: float = 0.8
    animate_max_s: float = 4.0


@dataclass
class AblationConfig:
    """Switch pipeline stages off to measure what each contributes (eval/baselines.py ablation systems).
    All True = the full system. Never turn these off in production."""

    # False: no confidence scoring (no verifier/self-consistency signals); escalation ignores confidence,
    # and the last step's answer is returned
    confidence_check: bool = True
    # False: run the first graph only, never climb the ladder
    escalation: bool = True
    # False: risk is forced to 0 ("none"): no risk-aware graphs, budgets, thresholds or high-risk escalation
    risk_estimator: bool = True
    # False: no per-query graph composition. The estimator still scores difficulty and risk, but every query
    # climbs the same fixed ladder (bare small model → RAG + medium → large → multi-model + verify): no
    # retrieval / calculator / OCR / 2-hop chosen per query, no difficulty-based model choice
    graph_builder: bool = True


@dataclass
class SemanticCacheConfig:
    """components/semantic_cache.py: answer a repeated question from an earlier answer, at cost 0.

    A hit needs (1) cosine similarity of the query embeddings >= ``similarity``, (2) risk below
    escalation.risk_gate, both by the free heuristic estimate of the new query and the stored risk of the cached one,
    and (3) with ``entity_guard``, the same numbers and the same content words (case, punctuation, plurals and filler
    words aside): embeddings score "Helix Atlas Pro 2" vs "Pro 3", or "$33" vs "$35", above 0.95. Only confident,
    final, low-risk answers are stored (never high-risk ones, never human-review, budget-limited or image questions).
    Entries are stamped with the mode, the embedder and a fingerprint of the models and the documents, so a cached
    answer never survives a model or knowledge-base change, and expire after ``ttl_s``."""

    enabled: bool = field(default_factory=lambda: _env("SEMANTIC_CACHE", True))
    similarity: float = field(default_factory=lambda: _env("SEMANTIC_CACHE_SIMILARITY", 0.95))
    embedder: str = field(default_factory=lambda: _env("SEMANTIC_CACHE_EMBEDDER", "auto"))   # auto | minilm | hash
    entity_guard: bool = field(default_factory=lambda: _env("SEMANTIC_CACHE_ENTITY_GUARD", True))
    path: Path = field(default_factory=lambda: Path(_env("SEMANTIC_CACHE_PATH", str(ROOT / "cache" / "semantic_cache.sqlite"))))
    ttl_s: float = field(default_factory=lambda: _env("SEMANTIC_CACHE_TTL_S", 7 * 24 * 3600.0))
    max_entries: int = field(default_factory=lambda: _env("SEMANTIC_CACHE_MAX_ENTRIES", 10_000))


@dataclass
class ApiConfig:
    """api.py (the OpenAI-compatible HTTP API): request limits and the per-request timeout."""
    max_body_bytes: int = field(default_factory=lambda: _env("API_MAX_BODY_BYTES", 1_000_000))
    max_messages: int = field(default_factory=lambda: _env("API_MAX_MESSAGES", 64))
    max_query_chars: int = field(default_factory=lambda: _env("API_MAX_QUERY_CHARS", 8_000))
    max_image_bytes: int = field(default_factory=lambda: _env("API_MAX_IMAGE_BYTES", 5_000_000))
    # a request is answered within this many seconds, or gets 504; the router is also given it as its latency cap,
    # so it stops escalating in time instead of running into the timeout
    timeout_s: float = field(default_factory=lambda: _env("API_TIMEOUT_S", 30.0))
    max_concurrent: int = field(default_factory=lambda: _env("API_MAX_CONCURRENT", 8))   # beyond this: 429
    log_requests: bool = field(default_factory=lambda: _env("API_LOG_REQUESTS", True))   # into runs.jsonl
    metrics_window: int = 10_000            # latencies kept for the p95 in /metrics


@dataclass
class UIConfig:
    """app.py (the dashboard): input limits, the hard timeout on a run, and where errors are logged."""

    max_query_chars: int = field(default_factory=lambda: _env("UI_MAX_QUERY_CHARS", 2_000))
    max_image_bytes: int = field(default_factory=lambda: _env("UI_MAX_IMAGE_BYTES", 10_000_000))
    # a run that has not finished after this is abandoned with a "provider unavailable" message, even outside demo
    # mode (each provider call also has its own timeout, config.ModelSpec.timeout_s)
    hard_timeout_s: float = field(default_factory=lambda: _env("UI_TIMEOUT_S", 90.0))
    error_log: Path = field(default_factory=lambda: Path(_env("APP_ERROR_LOG", str(ROOT / "logs" / "app_errors.log"))))


@dataclass
class Config:
    mode: str                                   # "live" | "mock"
    groq_api_key: str
    gemini_api_key: str
    small: ModelSpec
    medium: ModelSpec
    large: ModelSpec
    verifier: ModelSpec
    extractor: ModelSpec                        # LLM step of the calculator
    estimator: ModelSpec                        # router/estimator.py classification call
    judge: ModelSpec                            # eval/scoring.py LLM-as-judge for free-text answers
    thresholds: Thresholds = field(default_factory=Thresholds)
    budgets: Budgets = field(default_factory=Budgets)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    rag: RAGConfig = field(default_factory=RAGConfig)
    estimator_cfg: EstimatorConfig = field(default_factory=EstimatorConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    escalation: EscalationConfig = field(default_factory=EscalationConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    mock: MockConfig = field(default_factory=MockConfig)
    llm_cache: LLMCacheConfig = field(default_factory=LLMCacheConfig)
    failover: FailoverConfig = field(default_factory=FailoverConfig)
    demo: DemoConfig = field(default_factory=DemoConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    semantic_cache: SemanticCacheConfig = field(default_factory=SemanticCacheConfig)
    groq_reasoning_effort: str = _env("GROQ_REASONING_EFFORT", "low")   # gpt-oss models: low | medium | high
    gemini_thinking_level: str = _env("GEMINI_THINKING_LEVEL", "")       # e.g. "low" on Gemini 3.x
    log_path: Path = field(default_factory=lambda: Path(_env("RUNS_LOG", str(ROOT / "logs" / "runs.jsonl"))))
    # where the dashboard's Benchmark tab reads summary.csv, per_query.csv and the chart PNGs
    results_dir: Path = field(default_factory=lambda: Path(_env("RESULTS_DIR", str(ROOT / "results"))))
    # mock mode only: simulate real-model miscalibration (0 = off). Jitters reported confidence / logprobs by up to
    # this much and makes the small model occasionally give a confident wrong answer (probability = noise / 2).
    mock_noise: float = field(default_factory=lambda: _env("MOCK_CONFIDENCE_NOISE", 0.0))
    # thresholds and routing gates tuned on the dev split (scripts/tune.py); applied by load_config if present
    tuned_file: Path = field(default_factory=lambda: Path(_env("TUNED_FILE", str(ROOT / "data" / "tuned.json"))))
    tuned: Optional[dict] = None              # what was applied from tuned_file (params, split, date), if anything

    def spec(self, role: str) -> ModelSpec:
        """The ModelSpec for a role: small, medium, large, verifier, extractor, estimator or judge."""
        return {"small": self.small, "medium": self.medium, "large": self.large, "verifier": self.verifier,
                "extractor": self.extractor, "estimator": self.estimator, "judge": self.judge}[role]


def cost_usd(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    """Dollar cost of one call, from the configured per-1M-token prices."""
    return (input_tokens * spec.input_usd_per_m + output_tokens * spec.output_usd_per_m) / 1_000_000


LLM_PROVIDERS = ("auto", "live", "mock")
SIMULATED_LABEL = "SIMULATED"          # shown wherever mock-mode results appear (app, CLI, charts, files, logs)


def sim_tag(mode: str, sep: str = " · ") -> str:
    """'' in live mode, else e.g. ' · SIMULATED' for appending to headings and printouts."""
    return f"{sep}{SIMULATED_LABEL}" if mode == "mock" else ""


def llm_provider_mode(groq_key: str = "", gemini_key: str = "") -> str:
    """LLM_PROVIDER=mock → simulated models (no API calls, results labelled SIMULATED); =live → Groq / Gemini;
    =auto (default) → live when an API key is set, else mock. MODE=live|mock is still accepted (older name)."""
    raw = (os.getenv("LLM_PROVIDER") or os.getenv("MODE") or "auto").strip().lower()
    if raw not in LLM_PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {', '.join(LLM_PROVIDERS)}, not {raw!r}")
    if raw == "auto":
        return "live" if (groq_key or gemini_key) else "mock"
    return raw


# Parameters scripts/tune.py may tune (on the dev split only), with the env var that overrides each.
TUNABLE = {
    "accept.low": "ACCEPT_LOW", "accept.medium": "ACCEPT_MEDIUM", "accept.high": "ACCEPT_HIGH",
    "estimator.flag_threshold": "ESTIMATOR_FLAG_THRESHOLD",
    "large_model_difficulty": "LARGE_MODEL_DIFFICULTY",
    "graph.rag_large_difficulty": "GRAPH_RAG_LARGE_DIFFICULTY",
    "escalation.rag_min_p": "ESCALATION_RAG_MIN_P",
}


def get_param(cfg: "Config", name: str) -> float:
    """Current value of a tunable parameter (a key of TUNABLE)."""
    if name.startswith("accept."):
        return float(cfg.thresholds.accept[name.split(".", 1)[1]])
    obj, attr = {"estimator.flag_threshold": (cfg.estimator_cfg, "flag_threshold"),
                 "large_model_difficulty": (cfg.thresholds, "large_model_difficulty"),
                 "graph.rag_large_difficulty": (cfg.graph, "rag_large_difficulty"),
                 "escalation.rag_min_p": (cfg.escalation, "rag_min_p")}[name]
    return float(getattr(obj, attr))


def set_param(cfg: "Config", name: str, value: float) -> None:
    """Set a tunable parameter (a key of TUNABLE) on this config."""
    if name.startswith("accept."):
        cfg.thresholds.accept[name.split(".", 1)[1]] = float(value)
        return
    obj, attr = {"estimator.flag_threshold": (cfg.estimator_cfg, "flag_threshold"),
                 "large_model_difficulty": (cfg.thresholds, "large_model_difficulty"),
                 "graph.rag_large_difficulty": (cfg.graph, "rag_large_difficulty"),
                 "escalation.rag_min_p": (cfg.escalation, "rag_min_p")}[name]
    setattr(obj, attr, float(value))


def apply_tuned(cfg: "Config", path: Optional[Path] = None) -> Optional[dict]:
    """Apply data/tuned.json (written by scripts/tune.py from the dev split). An env var for a parameter wins."""
    import json

    p = Path(path or cfg.tuned_file)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("mode") and data["mode"] != cfg.mode:     # never apply simulator-tuned values to live runs (or back)
        cfg.tuned = {"file": str(p), "skipped": f"tuned in {data['mode']} mode, this run is {cfg.mode}"}
        return None
    applied = {}
    for name, v in (data.get("params") or {}).items():
        if name in TUNABLE and not os.getenv(TUNABLE[name]):
            set_param(cfg, name, v)
            applied[name] = v
    cfg.tuned = {"file": str(p), "split": data.get("split"), "created": data.get("created"), "params": applied}
    return cfg.tuned


def load_config(mode: str | None = None, apply_tuning: bool = True) -> Config:
    """Build the config from defaults + environment.

    The mode ("live" or "mock") comes from the ``mode`` argument, else LLM_PROVIDER (see llm_provider_mode), so
    the app and tests run offline whenever there are no keys.
    """
    groq_key = os.getenv("GROQ_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
    chosen = mode or llm_provider_mode(groq_key, gemini_key)
    small = _spec("small", "groq", "openai/gpt-oss-20b", 0.075, 0.30, 20)
    cfg = Config(
        mode=chosen,
        groq_api_key=groq_key,
        gemini_api_key=gemini_key,
        small=small,
        medium=_spec("medium", "groq", "openai/gpt-oss-120b", 0.15, 0.60, 30),
        large=_spec("large", "gemini", "gemini-3.5-flash", 1.50, 9.00, 45),
        verifier=_spec("verifier", "groq", "openai/gpt-oss-120b", 0.15, 0.60, 30),
        extractor=_spec("extractor", small.provider, small.model, small.input_usd_per_m, small.output_usd_per_m, 20),
        estimator=_spec("estimator", small.provider, small.model, small.input_usd_per_m, small.output_usd_per_m, 15),
        judge=_spec("judge", "groq", "openai/gpt-oss-120b", 0.15, 0.60, 30),
    )
    if apply_tuning:
        apply_tuned(cfg)
    apply_tier_costs(cfg)
    return cfg


def apply_tier_costs(cfg: Config, path: Optional[Path] = None) -> bool:
    """Load the logged per-tier averages (data/tier_costs.json, scripts/tier_costs.py) into cfg.budgets.tier_costs.
    Skipped when the file was made in another mode: simulated averages never plan a live run, or back."""
    import json

    p = Path(path or cfg.budgets.tier_costs_file)
    if not p.exists():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if data.get("mode") and data["mode"] != cfg.mode:
        return False
    cfg.budgets.tier_costs = dict(data.get("tiers", {}))
    return True


def apply_learned_thresholds(cfg: Config, path: Optional[Path] = None) -> bool:
    """Load thresholds saved by router/optimizer.py (data/thresholds.json), if present.
    Environment overrides (ACCEPT_LOW / MEDIUM / HIGH) still win."""
    import json

    p = Path(path or cfg.optimizer.thresholds_file)
    if not p.exists():
        return False
    try:
        saved = json.loads(p.read_text()).get("thresholds", {})
    except (OSError, ValueError):
        return False
    for tier, v in saved.items():
        if tier in cfg.thresholds.accept and not os.getenv(f"ACCEPT_{tier.upper()}"):
            cfg.thresholds.accept[tier] = float(v)
    return True


CONFIG = load_config()
if CONFIG.optimizer.load_learned:
    apply_learned_thresholds(CONFIG)
