"""Week 3: counterfactual explanations as search (uniform-cost search and A*).

Formulation
- State: the applicant's attribute vector in the original (decoded) attribute space.
  Only actionable or slow attributes can change; a state is identified by the tuple
  of those values, the rest are copied from the applicant.
- Actions: change one actionable attribute by one realistic step (ACTIONS below).
  Immutable attributes, including every protected attribute, have no actions.
- Step cost: from the counterfactual cost table.
- Goal test: re-run the same fitted pipeline and risk model on the modified record;
  the goal holds when the decision would be APPROVE, i.e. P(bad) <= threshold (the
  agent proposes rejection when P(bad) > threshold), AND no hard-reject rule fires.
- Budgets: a path-cost cap and a cap on nodes expanded. Failure within budget is
  reported with its reason, never silently.

Heuristic (A*), for a model whose logit is a sum of one term per attribute
(logistic regression, Naive Bayes):
    h(s) = max(0, z(s) - z*) / r
z(s) is the risk logit, z* = logit(threshold), and r is the largest logit reduction
any single action can achieve per unit of cost, computed exactly over every
transition the action can make. Each unit of cost lowers z by at most r, so h never
overestimates (admissible), and h(s) - h(s') <= c(s, s') (consistent).
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from credit_assistant import rules as rules_mod
from credit_assistant.data import CODEBOOK


@dataclass(frozen=True)
class Action:
    name: str
    attribute: str
    cost: float
    step: int | None = None              # numerical actions: signed step
    lower: int | None = None             # numerical actions: value may not go below this
    transitions: dict | None = None      # categorical actions: from-code -> to-code
    text: str = ""

    def apply(self, value):
        """New value, or None if the action does not apply to this value."""
        if self.step is not None:
            new = int(value) + self.step
            return new if new >= self.lower else None
        return self.transitions.get(value)


# Default counterfactual cost table (group to review; final table goes in Appendix D).
ACTIONS: tuple[Action, ...] = (
    Action("reduce_amount", "credit_amount", 1, step=-500, lower=250,
           text="reduce the credit amount by 500 DM (not below 250 DM)"),
    Action("reduce_duration", "duration", 1, step=-6, lower=4,
           text="reduce the duration by 6 months (not below 4 months)"),
    Action("lower_installment_rate", "installment_rate", 2, step=-1, lower=1,
           text="lower the installment-rate category by 1 (not below 1)"),
    Action("raise_savings", "savings", 3,
           transitions={"A65": "A61", "A61": "A62", "A62": "A63", "A63": "A64"},
           text="raise savings by one band (no account -> < 100 -> 100-500 -> 500-1000 -> >= 1000 DM)"),
    Action("raise_checking", "checking_status", 3,
           transitions={"A11": "A12", "A12": "A13", "A14": "A12"},
           text="raise the checking-account band by one (< 0 -> 0-200 -> >= 200 DM; no account -> 0-200 DM)"),
    Action("add_guarantor", "other_debtors", 4, transitions={"A101": "A103"},
           text="add a guarantor (only when there is none)"),
    Action("raise_employment", "employment", 5,
           transitions={"A71": "A72", "A72": "A73", "A73": "A74", "A74": "A75"},
           text="raise employment length by one band (can only increase)"),
)

MUTABLE = tuple(dict.fromkeys(a.attribute for a in ACTIONS))
IMMUTABLE = ("age", "personal_status_sex", "foreign_worker", "credit_history", "num_dependents")
MUTABILITY = {
    **{a: "actionable" for a in ("credit_amount", "duration", "installment_rate", "other_debtors",
                                 "savings", "checking_status")},
    "employment": "slow or costly (can only increase)",
    "housing": "slow or costly (no action in the default cost table)",
    **{a: "immutable" for a in IMMUTABLE},
}
assert not set(MUTABLE) & set(IMMUTABLE)
assert not set(MUTABLE) & set(config.PROTECTED_ATTRIBUTES)


def cost_table() -> pd.DataFrame:
    return pd.DataFrame([{"action": a.name, "attribute": a.attribute, "cost": a.cost, "description": a.text}
                         for a in ACTIONS])


# --------------------------------------------------------------------------- heuristic
def max_logit_drop(scorer, action: Action, upper: float) -> float:
    """Largest reduction of the logit that one application of `action` can produce.

    Exact for an additive scorer: categorical actions are checked over every
    transition; numerical actions over every integer value from the lowest legal
    starting point up to `upper`.
    """
    if action.step is not None:
        v_from = np.arange(action.lower - action.step, int(upper) + 1)
        if len(v_from) == 0:
            return -math.inf
        v_to = v_from + action.step
        drop = scorer.attribute_term(action.attribute, v_from) - scorer.attribute_term(action.attribute, v_to)
    else:
        frm = np.array(list(action.transitions), dtype=object)
        to = np.array([action.transitions[k] for k in frm], dtype=object)
        drop = scorer.attribute_term(action.attribute, frm) - scorer.attribute_term(action.attribute, to)
    return float(np.max(drop))


def max_drop_per_cost(scorer, record: dict, actions=ACTIONS) -> float:
    """r in the heuristic: max over actions of (largest logit drop) / cost."""
    if not getattr(scorer, "additive", False):
        raise ValueError("exact heuristic bound needs an additive scorer")
    pipe = scorer.pipeline
    uppers = []
    for a in actions:
        upper = 0
        if a.step is not None:
            j = pipe.numerical.index(a.attribute) if a.attribute in pipe.numerical else None
            upper = max(int(record[a.attribute]), int(pipe.train_max_[j]) if j is not None else 0)
        uppers.append(upper)
    cache = scorer.__dict__.setdefault("_r_cache", {})
    key = (tuple(a.name for a in actions), tuple(uppers))
    if key not in cache:                                # r depends only on the model and the bounds
        cache[key] = max([0.0] + [max_logit_drop(scorer, a, u) / a.cost for a, u in zip(actions, uppers)])
    return cache[key]


# --------------------------------------------------------------------------- search
@dataclass
class SearchResult:
    algorithm: str
    found: bool
    status: str                      # found | already_approved | node_cap | exhausted_within_cost_cap
    cost: float | None
    actions: list[str] = field(default_factory=list)
    changes: dict = field(default_factory=dict)   # attribute -> (original, new)
    p_start: float = float("nan")
    p_final: float = float("nan")
    nodes_expanded: int = 0
    nodes_generated: int = 0
    runtime_s: float = 0.0


def _batch_cols(record: dict, states: list[tuple], attrs: tuple[str, ...]) -> dict:
    k = len(states)
    cols = {a: np.repeat(np.asarray([v], dtype=object if isinstance(v, str) else np.int64), k)
            for a, v in record.items()}
    vals = list(zip(*states))
    for i, a in enumerate(attrs):
        cols[a] = np.asarray(vals[i], dtype=object if isinstance(vals[i][0], str) else np.int64)
    return cols


def counterfactual_search(record: dict, scorer, threshold: float, algorithm: str = "astar",
                          cost_cap: float = config.SEARCH_COST_CAP, node_cap: int = config.SEARCH_NODE_CAP,
                          actions=ACTIONS, hard_reject=rules_mod.hard_reject_mask, r: float | None = None
                          ) -> SearchResult:
    """Cheapest set of actionable changes that turns a proposed rejection into an approval."""
    if algorithm not in ("ucs", "astar"):
        raise ValueError(algorithm)
    t0 = time.perf_counter()
    record = {k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()}
    attrs = tuple(dict.fromkeys(a.attribute for a in actions))
    forbidden = set(attrs) & (set(config.PROTECTED_ATTRIBUTES) | set(IMMUTABLE))
    assert not forbidden, f"guardrail: actions may not change protected or immutable attributes {sorted(forbidden)}"
    frozen = {a: record[a] for a in record if a not in attrs}
    by_attr = {a: i for i, a in enumerate(attrs)}
    z_star = math.log(threshold / (1.0 - threshold))
    if algorithm == "astar":
        r = max_drop_per_cost(scorer, record, actions) if r is None else r

    def evaluate(states):
        cols = _batch_cols(record, states, attrs)
        for a, v in frozen.items():                    # guardrail: nothing outside `attrs` may change
            assert (cols[a] == v).all(), f"frozen attribute {a} changed"
        z = scorer.logit_cols(cols)
        goal = (z <= z_star) & ~hard_reject(cols)
        return z, goal

    def h(z):
        if algorithm == "ucs":
            return 0.0
        excess = max(0.0, z - z_star)
        if excess == 0.0:
            return 0.0
        return excess / r if r > 0 else math.inf

    start = tuple(record[a] for a in attrs)
    z0, g0 = evaluate([start])
    p_start = 1.0 / (1.0 + math.exp(-z0[0]))
    info = {start: (float(z0[0]), bool(g0[0]))}
    if g0[0]:
        return SearchResult(algorithm, True, "already_approved", 0.0, p_start=p_start, p_final=p_start,
                            runtime_s=time.perf_counter() - t0)

    tie = itertools.count()
    best_g = {start: 0.0}
    parent: dict = {start: None}
    frontier = [(h(info[start][0]), 0.0, next(tie), start)]
    closed: set = set()
    expanded = generated = 0
    status = "exhausted_within_cost_cap"
    goal_state = None
    while frontier:                                    # search expansion loop
        f, g, _, s = heapq.heappop(frontier)
        if s in closed or g > best_g[s]:
            continue
        if info[s][1]:
            goal_state, status = s, "found"
            break
        if expanded >= node_cap:
            status = "node_cap"
            break
        closed.add(s)
        expanded += 1
        new_states, new_g, via = [], [], []
        for a in actions:
            i = by_attr[a.attribute]
            nv = a.apply(s[i])
            if nv is None:
                continue
            ng = g + a.cost
            if ng > cost_cap:
                continue
            ns = s[:i] + (nv,) + s[i + 1:]
            if ns in closed or ng >= best_g.get(ns, math.inf):
                continue
            new_states.append(ns); new_g.append(ng); via.append(a.name)
        unseen = [ns for ns in new_states if ns not in info]
        if unseen:
            z, goal = evaluate(unseen)
            for ns, zi, gi in zip(unseen, z, goal):
                info[ns] = (float(zi), bool(gi))
        for ns, ng, an in zip(new_states, new_g, via):
            if ng < best_g.get(ns, math.inf):
                best_g[ns] = ng
                parent[ns] = (s, an)
                generated += 1
                heapq.heappush(frontier, (ng + h(info[ns][0]), ng, next(tie), ns))

    runtime = time.perf_counter() - t0
    if goal_state is None:
        return SearchResult(algorithm, False, status, None, p_start=p_start,
                            nodes_expanded=expanded, nodes_generated=generated, runtime_s=runtime)
    path, s = [], goal_state
    while parent[s] is not None:
        s, an = parent[s]
        path.append(an)
    path.reverse()
    changes = {a: (record[a], goal_state[i]) for i, a in enumerate(attrs) if goal_state[i] != record[a]}
    for a in config.PROTECTED_ATTRIBUTES:              # guardrail 3: protected attributes frozen
        assert a not in changes and a not in attrs, f"protected attribute {a} changed"
    z = info[goal_state][0]
    return SearchResult(algorithm, True, "found", best_g[goal_state], path, changes, p_start,
                        1.0 / (1.0 + math.exp(-z)), expanded, generated, runtime)


# --------------------------------------------------------------------------- plain language
_LABEL = {"credit_amount": "the credit amount", "duration": "the duration",
          "installment_rate": "the installment-rate category", "savings": "savings",
          "checking_status": "the checking-account balance", "other_debtors": "other debtors",
          "employment": "employment length"}


def _fmt(attr, v):
    if attr == "credit_amount":
        return f"{int(v):,} DM"
    if attr == "duration":
        return f"{int(v)} months"
    if attr in CODEBOOK:
        return CODEBOOK[attr][v]
    return str(v)


def describe(result: SearchResult) -> str:
    if result.status == "already_approved":
        return "No change is needed: the application would already be approved."
    if not result.found:
        reason = ("the node budget was used up" if result.status == "node_cap"
                  else f"no combination of permitted changes costing at most {config.SEARCH_COST_CAP} was enough")
        return (f"No counterfactual was found within budget ({reason}). "
                "A human reviewer should consider the case without a suggested change.")
    parts = [f"changing {_LABEL[a]} from {_fmt(a, o)} to {_fmt(a, n)}"
             for a, (o, n) in result.changes.items()]
    body = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return (f"{body[0].upper()}{body[1:]} would change the decision "
            f"(estimated risk {result.p_start:.2f} -> {result.p_final:.2f}; change cost {result.cost:g}).")
