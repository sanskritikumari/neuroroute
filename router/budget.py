"""Per-query budget: limits assigned from difficulty and risk, plus a hard stop rule.

    budget = assign_budget(estimate, planned_cost_usd=0.0012, planned_latency_ms=2700)
    budget.to_dict()      # {"max_cost_usd", "max_latency_ms", "max_escalation_steps", ...}

    # before every step the executor asks:
    decision = budget.check(next_ms, next_usd, escalation=True)
    if decision.stop:   ...   # hard stop: decision.reason says which limit
    budget.charge(result)     # after the step

How limits are assigned (all knobs in ``config.Budgets``):
  1. base limits from the risk tier (low / medium / high)
  2. scaled up by difficulty: x (1 + scale * difficulty)
  3. raised, if needed, to cover the planned graph x plan_headroom, so the plan itself
     can always run and there is room to escalate
  4. capped by the absolute ceilings, which nothing can exceed
  Escalation steps: base per risk tier, +1 for hard queries, capped absolutely.

Hard stop rule. A step is refused, and the query stops with the best answer so far,
when any of these would be breached:
  * spent cost + expected cost of the step  > max_cost_usd
  * elapsed time + expected latency          > max_latency_ms
  * escalations so far                       >= max_escalation_steps   (escalation steps only)
  * the absolute ceilings                    (always, whatever the per-query limits)
Limits are checked BEFORE a step starts, so a query never knowingly overspends.
``time_left_ms`` gives the remaining deadline, so callers can shorten provider timeouts.

Caller caps (``neuroroute(..., max_cost_usd=, max_latency_ms=)``): ``apply_caps`` lowers the limits to the caller's
caps (a cap never raises them) and keeps the system limits, so ``limited_by_caps`` can tell when a step is refused
because of the caller's cap rather than the system budget. ``expected_attempt`` estimates an attempt at a ladder
tier from the logged averages in ``config.budgets.tier_costs`` (scripts/tier_costs.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from config import CONFIG, Config, cost_usd

if TYPE_CHECKING:
    from router.graph_builder import ExecutionGraph

NON_LLM_EXPECTED = {"rag": (60.0, 0.0), "calculator": (5.0, 0.0), "vision": (900.0, 0.0)}   # (ms, usd) planning estimates
COMPONENT_ROLE = {"small_llm": "small", "medium_llm": "medium", "large_llm": "large", "verifier": "verifier"}


def estimate_cost(role: str, input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
                  cfg: Optional[Config] = None) -> tuple[float, float]:
    """(expected latency ms, expected USD) of one call, before making it.
    ``role`` is an LLM role (small / large / verifier / extractor / estimator) or rag / calculator."""
    cfg = cfg or CONFIG
    if role in NON_LLM_EXPECTED:
        return NON_LLM_EXPECTED[role]
    b = cfg.budgets
    t_in = input_tokens if input_tokens is not None else b.base_prompt_tokens
    t_out = output_tokens if output_tokens is not None else b.expected_output_tokens.get(role, 150)
    return b.expected_ms.get(role, 1000.0), cost_usd(cfg.spec(role), t_in, t_out)


@dataclass
class Decision:
    stop: bool
    reason: str = ""

    def __bool__(self) -> bool:      # truthy = allowed
        return not self.stop


@dataclass
class Budget:
    max_cost_usd: float
    max_latency_ms: float
    max_escalation_steps: int
    risk_tier: str = "low"
    rationale: list = field(default_factory=list)
    absolute_max_cost_usd: float = 0.05
    absolute_max_latency_ms: float = 30000.0
    spent_usd: float = 0.0
    spent_ms: float = 0.0
    escalations: int = 0
    started_at: float = field(default_factory=time.perf_counter)
    charges: list = field(default_factory=list)
    stopped: Optional[str] = None
    # caller caps (None = not set) and the system limits they were applied over
    cap_cost_usd: Optional[float] = None
    cap_latency_ms: Optional[float] = None
    system_max_cost_usd: Optional[float] = None
    system_max_latency_ms: Optional[float] = None

    # ------------------------------------------------------------- caller caps
    def apply_caps(self, max_cost_usd: Optional[float] = None, max_latency_ms: Optional[float] = None) -> "Budget":
        """Lower the limits to the caller's caps (never raise them). Returns self."""
        if self.system_max_cost_usd is None:
            self.system_max_cost_usd, self.system_max_latency_ms = self.max_cost_usd, self.max_latency_ms
        if max_cost_usd is not None:
            self.cap_cost_usd = float(max_cost_usd)
            if self.cap_cost_usd < self.max_cost_usd:
                self.max_cost_usd = self.cap_cost_usd
            self.rationale.append(f"caller cap: ${self.cap_cost_usd:.5f} per query"
                                  + ("" if self.max_cost_usd == self.cap_cost_usd else " (system limit is lower)"))
        if max_latency_ms is not None:
            self.cap_latency_ms = float(max_latency_ms)
            if self.cap_latency_ms < self.max_latency_ms:
                self.max_latency_ms = self.cap_latency_ms
            self.rationale.append(f"caller cap: {self.cap_latency_ms:.0f} ms per query"
                                  + ("" if self.max_latency_ms == self.cap_latency_ms else " (system limit is lower)"))
        return self

    @property
    def capped(self) -> bool:
        """True when a caller cap is lower than the system limit it replaced."""
        return (self.system_max_cost_usd is not None and
                (self.max_cost_usd < self.system_max_cost_usd or self.max_latency_ms < self.system_max_latency_ms))

    def limited_by_caps(self, next_ms: float = 0.0, next_usd: float = 0.0) -> bool:
        """True when a step that does not fit now WOULD fit under the system limits: the caller's cap is binding."""
        if not self.capped or not self.check(next_ms, next_usd).stop:
            return False
        sys_usd = min(self.system_max_cost_usd, self.absolute_max_cost_usd)
        sys_ms = min(self.system_max_latency_ms, self.absolute_max_latency_ms)
        return self.spent_usd + next_usd <= sys_usd + 1e-12 and self.spent_ms + next_ms <= sys_ms

    # ------------------------------------------------------------- state
    @property
    def remaining_usd(self) -> float:
        """Money left in this query's budget."""
        return max(0.0, self.max_cost_usd - self.spent_usd)

    @property
    def remaining_ms(self) -> float:
        """Time left in this query's budget."""
        return max(0.0, self.max_latency_ms - self.spent_ms)

    def time_left_ms(self) -> float:
        """Remaining latency budget by the wall clock (for provider timeouts)."""
        elapsed = (time.perf_counter() - self.started_at) * 1000
        return max(0.0, self.max_latency_ms - max(elapsed, self.spent_ms))

    # -------------------------------------------------------- hard stop
    def check(self, next_ms: float = 0.0, next_usd: float = 0.0, escalation: bool = False) -> Decision:
        """May the next step run? Checked before every step."""
        if self.stopped:
            return Decision(True, self.stopped)
        if self.spent_usd + next_usd > min(self.max_cost_usd, self.absolute_max_cost_usd) + 1e-12:
            return Decision(True, f"cost limit: ${self.spent_usd:.5f} spent + ${next_usd:.5f} > ${self.max_cost_usd:.5f}")
        if self.spent_ms + next_ms > min(self.max_latency_ms, self.absolute_max_latency_ms):
            return Decision(True, f"latency limit: {self.spent_ms:.0f} + {next_ms:.0f} ms > {self.max_latency_ms:.0f} ms")
        if escalation and self.escalations >= self.max_escalation_steps:
            return Decision(True, f"escalation limit: {self.escalations} of {self.max_escalation_steps} steps used")
        return Decision(False)

    def charge(self, result: dict, label: str = "", wall_ms: Optional[float] = None, escalation: bool = False) -> None:
        """Record a finished step. For parallel stages pass the stage's wall time as ``wall_ms``
        on one node and 0 on the others, so latency is not double-counted."""
        ms = result["latency_ms"] if wall_ms is None else wall_ms
        self.spent_ms += ms
        self.spent_usd += result["cost_usd"]
        self.escalations += int(escalation)
        self.charges.append({"label": label or result.get("metadata", {}).get("component", "?"),
                             "ms": round(ms, 1), "usd": result["cost_usd"], "escalation": escalation})
        # a breach after the fact (a step ran slower than expected) is also a hard stop
        if self.spent_usd > min(self.max_cost_usd, self.absolute_max_cost_usd):
            self.stopped = "cost limit reached"
        elif self.spent_ms > min(self.max_latency_ms, self.absolute_max_latency_ms):
            self.stopped = "latency limit reached"

    @classmethod
    def from_dict(cls, d: dict) -> "Budget":
        """Rebuild a fresh (unspent) budget from ExecutionGraph.budget / Budget.to_dict()."""
        b = cls(d["max_cost_usd"], d["max_latency_ms"], d["max_escalation_steps"], d.get("risk_tier", "low"),
                list(d.get("rationale", [])), d.get("absolute_max_cost_usd", 0.05),
                d.get("absolute_max_latency_ms", 30000.0))
        b.cap_cost_usd, b.cap_latency_ms = d.get("cap_cost_usd"), d.get("cap_latency_ms")
        b.system_max_cost_usd, b.system_max_latency_ms = d.get("system_max_cost_usd"), d.get("system_max_latency_ms")
        return b

    def to_dict(self) -> dict:
        """JSON-serialisable view of the budget and what has been spent."""
        return {"max_cost_usd": round(self.max_cost_usd, 6), "max_latency_ms": round(self.max_latency_ms, 1),
                "max_escalation_steps": self.max_escalation_steps, "risk_tier": self.risk_tier,
                "rationale": self.rationale, "spent_usd": self.spent_usd, "spent_ms": round(self.spent_ms, 1),
                "escalations": self.escalations, "stopped": self.stopped,
                "absolute_max_cost_usd": self.absolute_max_cost_usd,
                "absolute_max_latency_ms": self.absolute_max_latency_ms,
                "cap_cost_usd": self.cap_cost_usd, "cap_latency_ms": self.cap_latency_ms,
                "system_max_cost_usd": self.system_max_cost_usd, "system_max_latency_ms": self.system_max_latency_ms}


def assign_budget(difficulty: float, risk: float, risk_tier: str, planned_cost_usd: float = 0.0,
                  planned_latency_ms: float = 0.0, cfg: Optional[Config] = None) -> Budget:
    """Limits for one query from its difficulty and risk (see module docstring)."""
    cfg = cfg or CONFIG
    b = cfg.budgets
    why = [f"{risk_tier}-risk base: ${b.max_cost_usd[risk_tier]:.4f}, {b.max_latency_ms[risk_tier]:.0f} ms, "
           f"{b.max_escalation_steps[risk_tier]} escalation steps"]
    cost = b.max_cost_usd[risk_tier] * (1 + b.difficulty_cost_scale * difficulty)
    lat = b.max_latency_ms[risk_tier] * (1 + b.difficulty_latency_scale * difficulty)
    why.append(f"difficulty {difficulty:.2f}: cost x{1 + b.difficulty_cost_scale * difficulty:.2f}, "
               f"latency x{1 + b.difficulty_latency_scale * difficulty:.2f}")
    need_cost, need_lat = planned_cost_usd * b.plan_headroom, planned_latency_ms * b.plan_headroom
    if need_cost > cost or need_lat > lat:
        cost, lat = max(cost, need_cost), max(lat, need_lat)
        why.append(f"raised to cover the planned graph x{b.plan_headroom}")
    steps = b.max_escalation_steps[risk_tier] + (1 if difficulty >= b.hard_query_extra_step_at else 0)
    if difficulty >= b.hard_query_extra_step_at:
        why.append("+1 escalation step for a hard query")
    capped = cost > b.absolute_max_cost_usd or lat > b.absolute_max_latency_ms or steps > b.absolute_max_escalation_steps
    cost, lat = min(cost, b.absolute_max_cost_usd), min(lat, b.absolute_max_latency_ms)
    steps = min(steps, b.absolute_max_escalation_steps)
    if capped:
        why.append("capped at the absolute ceiling")
    return Budget(cost, lat, steps, risk_tier, why, b.absolute_max_cost_usd, b.absolute_max_latency_ms)


def expected_attempt(tier: str, first: bool, plan_ms: float, plan_usd: float, cfg: Optional[Config] = None,
                     risk_tier: Optional[str] = None) -> tuple[float, float, str]:
    """(ms, usd, source) expected for one attempt at a ladder tier, before it runs, from the logged averages
    (first attempts and escalations apart: an escalation reuses retrieval already paid for), needing at least
    ``budgets.tier_costs_min_n`` logged attempts:
      1. the average for this tier at this risk tier, else
      2. the pooled average, except at high risk (high-risk graphs carry a verifier or a second model that pooled
         attempts mostly lack, so a pooled average would under-price them), else
      3. the graph's own planning estimate."""
    cfg = cfg or CONFIG
    kind = "first" if first else "escalation"
    rows = cfg.budgets.tier_costs.get(tier) or {}
    keys = ([f"{kind}@{risk_tier}"] if risk_tier else []) + ([kind] if risk_tier != "high" else [])
    for key in keys:
        row = rows.get(key) or {}
        if row.get("n", 0) >= cfg.budgets.tier_costs_min_n:
            scope = f" at {risk_tier} risk" if "@" in key else ""
            return float(row["latency_ms"]), float(row["cost_usd"]), f"logged average of {int(row['n'])} attempts{scope}"
    return plan_ms, plan_usd, "planning estimate"


def calibrate_graph(graph: "ExecutionGraph", ms: float, usd: float, plan_ms: float, plan_usd: float) -> None:
    """Scale every node's planning estimate so the graph's expected attempt matches (ms, usd), the logged average.
    The executor checks each stage against these per-node estimates, so this keeps its checks consistent with the
    estimate the pipeline used to decide the attempt fits."""
    fm = ms / plan_ms if plan_ms > 0 else 1.0
    fu = usd / plan_usd if plan_usd > 0 else 1.0
    for n in graph.nodes:
        n.expected_ms *= fm
        n.expected_usd *= fu
