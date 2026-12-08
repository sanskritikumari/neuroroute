"""Confidence: several signals → one 0-1 score, with self-consistency only when needed.

    scorer = ConfidenceScorer(cfg, components)
    res = scorer.score(query, answer, model_component="small_llm", context=ctx,
                       logprobs=..., verifier={...}, chunks=[...], calculation={...},
                       other_answers=[...], self_reported=0.8, budget=budget)
    res.score, res.signals, res.self_consistency_computed, res.reason

Signals (each 0-1, or missing):
  1. self_consistency  sample the answer N times at temperature > 0 with the same model and context;
                       agreement = share of samples matching the answer. Short answers use exact /
                       normalised match (numbers compared numerically); long answers use embedding
                       cosine similarity (Chroma's local MiniLM if installed, else TF-IDF).
                       EXPENSIVE (N extra calls), so in "auto" mode it runs only when the cheap
                       signals are inconclusive and the budget allows.
  2. logprob           mean token probability exp(mean logprob), when the provider returns logprobs.
  3. verifier          the verifier's score for this exact answer. If it judged a different answer
                       and rejected it, this answer gets no verifier signal.
  4. grounding         if RAG ran: share of the answer's key tokens found in the retrieved chunks,
                       blended with retrieval similarity. If the calculator ran: whether the answer
                       matches its result. Missing for yes/no answers, which can't be grounded lexically.
  Free extras, configurable (set the weight to 0 to disable):
  5. cross_model       agreement with an independent second model, if one ran.
  6. self_reported     the model's own stated confidence (unreliable, so weighted low).

Final score = weighted average over the AVAILABLE signals (weights renormalised; missing signals are
skipped, not zeroed). Abstentions ("I don't know") are capped. Weights and thresholds: config.ConfidenceConfig.

"Inconclusive" = cheap signals carry too little weight, disagree with each other by more than
max_signal_spread, or land inside the uncertain band [uncertain_low, uncertain_high].
"""
from __future__ import annotations

import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Iterable, Optional

from config import CONFIG, Config

if TYPE_CHECKING:
    from router.budget import Budget

STOP = set("the a an of to for is are was were be been in on at by with and or as it its this that what which who "
           "how much many does do i you per our their there".split())
ABSTAIN = re.compile(r"\b(don'?t know|do not know|unknown|not sure|cannot (determine|answer|say)|no information|"
                     r"unable to|no idea|not certain|can'?t (tell|say|answer|determine)|insufficient (information|context))\b",
                     re.I)
CHEAP = ("verifier", "grounding", "logprob", "cross_model", "self_reported")


# ------------------------------------------------------------ answer helpers
def norm(s: str) -> str:
    """Lower-case, strip accents, punctuation and articles, and collapse whitespace, for answer comparison."""
    s = str(s).lower().replace(",", "")
    s = re.sub(r"[^\w.%$ -]", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


def is_abstention(answer: str) -> bool:
    """True when the answer declines to answer ('I don't know', 'unknown', 'cannot determine', ...)."""
    return not str(answer).strip() or bool(ABSTAIN.search(str(answer)))


def short_match(a: str, b: str) -> bool:
    """Equivalence for short answers: normalised equality, single-number equality, or containment."""
    x, y = norm(a), norm(b)
    if not x or not y:
        return False
    if x == y:
        return True
    nx, ny = re.findall(r"-?\d+(?:\.\d+)?", x), re.findall(r"-?\d+(?:\.\d+)?", y)
    if len(nx) == 1 and len(ny) == 1:
        return float(nx[0]) == float(ny[0])
    s, l = sorted((x, y), key=len)
    return len(s) >= 2 and re.search(rf"(?<![\w.]){re.escape(s)}(?![\w])", l) is not None


class Embedder:
    """Sentence embeddings for long-answer agreement: Chroma's local MiniLM, else TF-IDF."""

    def __init__(self, backend: str = "auto"):
        self.fn, self.backend = None, "tfidf"
        if backend in ("auto", "chroma"):
            try:
                from chromadb.utils import embedding_functions

                self.fn, self.backend = embedding_functions.DefaultEmbeddingFunction(), "chroma-minilm"
            except Exception:  # noqa: BLE001 - chromadb missing or model unavailable
                if backend == "chroma":
                    raise

    def similarities(self, ref: str, others: list[str]) -> list[float]:
        """Cosine similarity of ``ref`` to each of ``others`` (Chroma MiniLM embeddings, else TF-IDF)."""
        import numpy as np

        vecs = None
        if self.fn is not None:
            try:
                vecs = np.array(self.fn([ref, *others]), dtype=float)
            except Exception:  # noqa: BLE001 - embedding model unavailable (e.g. offline): use TF-IDF from now on
                self.fn, self.backend = None, "tfidf"
        if vecs is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vecs = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform([ref, *others]).toarray()
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
        return [float(v) for v in vecs[1:] @ vecs[0]]


def agreement(answer: str, samples: list[str], cfg: Config, embedder: Optional[Embedder] = None) -> tuple[float, str, list]:
    """Share of samples agreeing with ``answer``: (score, method, per-sample values)."""
    if not samples:
        return 0.0, "none", []
    long = max(len(answer.split()), *(len(s.split()) for s in samples)) > cfg.confidence.short_answer_max_words
    if not long:
        hits = [1.0 if (short_match(answer, s) and not is_abstention(s)) else 0.0 for s in samples]
        return sum(hits) / len(hits), "exact", hits
    emb = embedder or Embedder(cfg.confidence.embedding_backend)
    floor = cfg.confidence.embedding_floor
    sims = emb.similarities(answer, samples)
    vals = [max(0.0, (s - floor) / (1 - floor)) for s in sims]
    return sum(vals) / len(vals), f"embedding ({emb.backend})", [round(s, 3) for s in sims]


def grounding_score(answer: str, chunks: Optional[list], calculation: Optional[dict]) -> Optional[tuple[float, str]]:
    """Evidence support for the answer, or None when there's no evidence to check against."""
    if calculation and calculation.get("value") is not None:
        ok = short_match(answer, str(calculation["value"]))
        return (1.0 if ok else 0.1), f"calculator {'matches' if ok else 'disagrees'} ({calculation['value']})"
    if not chunks:
        return None
    a = norm(answer)
    if not a or a in ("yes", "no") or is_abstention(answer):
        return None
    text = norm(" ".join(c["text"] for c in chunks))
    keys = [t for t in re.findall(r"\$?\d+(?:\.\d+)?%?|[a-z][a-z'-]+", a) if t not in STOP]
    if not keys:
        return None
    found = [t for t in keys if re.search(rf"(?<![\w.]){re.escape(t)}(?![\w])", text)]
    wt = lambda t: 2.0 if re.search(r"\d", t) else 1.0  # noqa: E731 - numbers carry the facts
    support = sum(wt(t) for t in found) / sum(wt(t) for t in keys)
    top_sim = max(float(c.get("similarity", 0.0)) for c in chunks)
    score = 0.75 * support + 0.25 * min(1.0, top_sim)
    return score, f"{len(found)}/{len(keys)} answer tokens found in retrieved chunks (top similarity {top_sim:.2f})"


# ---------------------------------------------------------------- results
@dataclass
class Signal:
    value: Optional[float]           # None = not available
    weight: float
    detail: str = ""

    @property
    def available(self) -> bool:
        """True when this signal has a value (missing signals drop out and the weights renormalise)."""
        return self.value is not None and self.weight > 0


@dataclass
class ConfidenceResult:
    score: float
    signals: dict                     # name -> Signal
    cheap_score: Optional[float]
    self_consistency_computed: bool
    reason: str                       # why self-consistency did or didn't run
    samples: list = field(default_factory=list)
    extra_cost_usd: float = 0.0       # cost of the self-consistency samples
    extra_latency_ms: float = 0.0     # samples run in parallel: slowest sample
    abstention: bool = False
    claims: Optional[dict] = None     # claim-level verification (components/claims.py), when documents were retrieved

    def to_dict(self) -> dict:
        """JSON-serialisable view: final score, every signal with its weight, and why self-consistency ran or not."""
        d = asdict(self)
        d["signals"] = {k: {**asdict(v), "available": v.available} for k, v in self.signals.items()}
        return d


def weighted(signals: dict, names: Iterable[str]) -> tuple[Optional[float], float, float]:
    """(weighted average, total weight used, spread) over the available signals among ``names``."""
    av = [signals[n] for n in names if n in signals and signals[n].available]
    if not av:
        return None, 0.0, 0.0
    w = sum(s.weight for s in av)
    vals = [s.value for s in av]
    return sum(s.value * s.weight for s in av) / w, w, max(vals) - min(vals)


# ----------------------------------------------------------------- scorer
class ConfidenceScorer:
    def __init__(self, cfg: Optional[Config] = None, components: Optional[dict] = None,
                 embedder: Optional[Embedder] = None):
        self.cfg = cfg or CONFIG
        self.cc = self.cfg.confidence
        self.components = components or {}
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        """The embedder for long-answer agreement, created on first use."""
        if self._embedder is None:
            self._embedder = Embedder(self.cc.embedding_backend)
        return self._embedder

    def inconclusive(self, signals: dict) -> tuple[bool, str, Optional[float]]:
        """Whether the cheap signals leave the answer uncertain enough to pay for self-consistency: (yes/no, why, cheap score)."""
        score, w, spread = weighted(signals, CHEAP)
        total = sum(v for v in self.cc.weights.values() if v > 0)
        share = w / total if total else 0.0
        if score is None or share < self.cc.min_cheap_weight:
            return True, f"cheap signals carry too little weight ({share:.0%} < {self.cc.min_cheap_weight:.0%})", score
        if spread > self.cc.max_signal_spread:
            return True, f"cheap signals disagree (spread {spread:.2f})", score
        if self.cc.uncertain_low < score < self.cc.uncertain_high:
            return True, f"cheap score {score:.2f} is in the uncertain band", score
        return False, f"cheap signals are conclusive ({score:.2f}, {share:.0%} of weight)", score

    def sample(self, query: str, component: str, context: Optional[dict], n: int) -> tuple[list[str], float, float]:
        """N answers at temperature > 0, in parallel. Returns (answers, cost, latency of slowest)."""
        comp = self.components.get(component)
        if comp is None:
            raise ValueError(f"no component '{component}' to sample from")
        ctx = {**(context or {}), "temperature": self.cc.sample_temperature}
        with ThreadPoolExecutor(max_workers=n) as pool:
            outs = list(pool.map(lambda i: comp.run(query, {**ctx, "sample_id": i}), range(n)))
        good = [o for o in outs if not o["metadata"].get("error")]
        return ([o["answer"] for o in good], sum(o["cost_usd"] for o in outs),
                max((o["latency_ms"] for o in outs), default=0.0))

    def score(self, query: str, answer: str, *, model_component: Optional[str] = None,
              context: Optional[dict] = None, logprobs: Optional[dict] = None, verifier: Optional[dict] = None,
              chunks: Optional[list] = None, calculation: Optional[dict] = None,
              other_answers: Optional[list] = None, self_reported: Optional[float] = None,
              budget: Optional[Budget] = None, mode: Optional[str] = None) -> ConfidenceResult:
        """Combine every available signal into one 0-1 confidence; runs self-consistency only when the cheap signals are inconclusive and the budget allows."""
        W, mode = self.cc.weights, mode or self.cc.self_consistency_mode
        sig: dict[str, Signal] = {}

        lp = (logprobs or {}).get("avg_prob")
        sig["logprob"] = Signal(float(lp) if lp is not None else None, W["logprob"],
                                f"mean token probability {lp:.3f}" if lp is not None else "provider returned no logprobs")
        if verifier and verifier.get("verified_answer") is not None and short_match(verifier["verified_answer"], answer):
            sig["verifier"] = Signal(float(verifier.get("score", 0.0)), W["verifier"],
                                     f"{verifier.get('verdict')}: {verifier.get('reason', '')}"[:160])
        else:
            sig["verifier"] = Signal(None, W["verifier"], "verifier did not judge this answer")
        g = grounding_score(answer, chunks, calculation)
        sig["grounding"] = Signal(g[0] if g else None, W["grounding"], g[1] if g else "no evidence to ground against")
        report = None
        if chunks and self.cc.claim_check:
            from components.claims import check_claims

            report = check_claims(answer, chunks, query, llm=self.cc.claim_llm, cfg=self.cfg)
            if report is not None and len(report.claims) >= 2 and sig["grounding"].available:
                share = report.supported_share
                if share < sig["grounding"].value:          # a long answer is only as grounded as its claims
                    sig["grounding"] = Signal(share, W["grounding"],
                                              f"{sig['grounding'].detail}; claims: {share:.0%} supported")
        others = [o for o in (other_answers or []) if o]
        if others:
            agr = sum(short_match(answer, o) for o in others) / len(others)
            sig["cross_model"] = Signal(agr, W["cross_model"], f"{int(agr * len(others))}/{len(others)} other models agree")
        else:
            sig["cross_model"] = Signal(None, W["cross_model"], "no second model ran")
        sig["self_reported"] = Signal(float(self_reported) if self_reported is not None else None,
                                      W["self_reported"], "model's stated confidence")
        sig["self_consistency"] = Signal(None, W["self_consistency"], "not computed")

        abstain = is_abstention(answer)
        incon, why, cheap = self.inconclusive(sig)
        extra_usd = extra_ms = 0.0
        samples: list[str] = []
        computed = False
        run = (mode == "always") or (mode == "auto" and incon)
        if abstain:
            run, why = False, "answer is an abstention: no point sampling it"
        elif mode == "never":
            why = "self-consistency disabled"
        elif not run:
            pass
        elif not model_component or model_component not in self.components:
            run, why = False, f"{why}; but no model available to sample"
        if run and budget is not None:
            from router.budget import COMPONENT_ROLE, estimate_cost

            ms, usd = estimate_cost(COMPONENT_ROLE.get(model_component, "small"), cfg=self.cfg)
            d = budget.check(ms, usd * self.cc.n_samples)
            if d.stop:
                run, why = False, f"{why}; skipped, budget: {d.reason}"
        if run:
            t0 = time.perf_counter()
            samples, extra_usd, extra_ms = self.sample(query, model_component, context, self.cc.n_samples)
            extra_ms = extra_ms or (time.perf_counter() - t0) * 1000
            val, method, per = agreement(answer, samples, self.cfg, self.embedder if samples else None)
            sig["self_consistency"] = Signal(val if samples else None, W["self_consistency"],
                                             f"{method}: {per} over {len(samples)} samples at T={self.cc.sample_temperature}")
            computed = True
            why = ("ran: " if mode == "auto" else "ran (mode=always): ") + why

        score, _, _ = weighted(sig, list(sig))
        final = self.cc.no_signal_score if score is None else score
        if abstain:
            final = min(final, self.cc.abstention_cap)
        if report is not None and report.contradicted:     # the sources say otherwise: never accept it as confident
            final = min(final, self.cc.claim_contradicted_cap)
        return ConfidenceResult(round(final, 4), sig, None if cheap is None else round(cheap, 4), computed, why,
                                samples, extra_usd, extra_ms, abstain, report.to_dict() if report else None)


# ------------------------------------------------------- executor selector
@dataclass
class Selection:
    node_id: Optional[str]
    answer: str
    confidence: float
    reason: str
    result: Optional[ConfidenceResult]
    candidates: dict                  # node_id -> cheap confidence result dict
    extra_cost_usd: float = 0.0
    extra_latency_ms: float = 0.0


def select_answer(scorer: ConfidenceScorer, query: str, traces: list, contexts: dict,
                  budget: Optional[Budget] = None) -> Selection:
    """Score every answer candidate with the cheap signals, pick the best, then (if inconclusive
    and affordable) run self-consistency on that one only."""
    answers = [t for t in traces if t.role in ("answer", "second_opinion") and t.status in ("ok", "reused") and t.answer]
    if not answers:
        return Selection(None, "", 0.0, "no answer was produced", None, {})
    ver = next((t for t in traces if t.role == "verify" and t.status == "ok"), None)
    vinfo = None  # noqa
    if ver is not None:
        vinfo = {"verified_answer": ver.metadata.get("verified_answer"), "score": ver.metadata.get("score", 0.0),
                 "verdict": ver.metadata.get("verdict"), "reason": ver.metadata.get("reason", "")}

    def evidence(t):
        ctx = contexts.get(t.node_id, {})
        others = [o.answer for o in answers if o is not t]
        return dict(model_component=t.component, context=ctx, logprobs=t.logprobs, verifier=vinfo,
                    chunks=ctx.get("chunks"), calculation=ctx.get("calculation"), other_answers=others,
                    self_reported=t.metadata.get("self_confidence"))

    cheap = {t.node_id: scorer.score(query, t.answer, mode="never", **evidence(t)) for t in answers}
    rank = {"large_llm": 3, "medium_llm": 2, "small_llm": 1}
    best = max(answers, key=lambda t: (cheap[t.node_id].score, rank.get(t.component, 0)))
    final = scorer.score(query, best.answer, budget=budget, **evidence(best))
    why = "only answer" if len(answers) == 1 else f"highest confidence of {len(answers)} answers"
    return Selection(best.node_id, best.answer, final.score, why, final,
                     {k: v.to_dict() for k, v in cheap.items()}, final.extra_cost_usd, final.extra_latency_ms)
