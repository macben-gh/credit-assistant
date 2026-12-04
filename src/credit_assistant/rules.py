"""Week 4: lending-policy rule base and forward chaining.

THE RULES ARE GROUP-DESIGNED, ILLUSTRATIVE POLICIES. THEY ARE NOT REAL BANK POLICY.

Knowledge representation
- Base facts are derived from one application by simple tests on its attributes.
  Each base fact declares the attributes it reads, so the code can check that no
  rule depends on a protected attribute.
- Rules are definite (Horn) clauses: premise_1 AND ... AND premise_k -> conclusion.
  Two rules with the same conclusion express a disjunction.
- Forward chaining applies every rule whose premises are all known facts, adds its
  conclusion, and repeats until a pass adds nothing new (the fixed point). The trace
  records each firing in order.

Outcome facts
- hard_reject: the policy forbids automated approval; the agent proposes rejection
  (which still goes to a human) and the counterfactual goal requires it to be absent.
- refer_for_review: the policy asks a human to look at the file even if the model
  would approve.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

import config

HARD_REJECT = "hard_reject"
REFER = "refer_for_review"

# Illustrative policy limits (group-designed).
LARGE_AMOUNT_DM = 7500
LONG_TERM_MONTHS = 36


@dataclass(frozen=True)
class BaseFact:
    name: str
    attributes: tuple[str, ...]
    test: Callable[[dict], np.ndarray]
    text: str


@dataclass(frozen=True)
class Rule:
    rule_id: str
    premises: tuple[str, ...]
    conclusion: str
    kind: str          # "inference", "hard_reject" or "refer"
    text: str


def _eq(col, code):
    return lambda c: np.asarray(c[col]) == code


BASE_FACTS: tuple[BaseFact, ...] = (
    BaseFact("overdrawn_account", ("checking_status",), _eq("checking_status", "A11"),
             "checking account balance below 0 DM"),
    BaseFact("low_savings", ("savings",), _eq("savings", "A61"), "savings below 100 DM"),
    BaseFact("large_amount", ("credit_amount",),
             lambda c: np.asarray(c["credit_amount"]) > LARGE_AMOUNT_DM,
             f"credit amount above {LARGE_AMOUNT_DM:,} DM"),
    BaseFact("long_term", ("duration",), lambda c: np.asarray(c["duration"]) > LONG_TERM_MONTHS,
             f"duration above {LONG_TERM_MONTHS} months"),
    BaseFact("high_installment_burden", ("installment_rate",),
             lambda c: np.asarray(c["installment_rate"]) >= 4,
             "installment rate in the highest category (4)"),
    BaseFact("past_payment_delay", ("credit_history",), _eq("credit_history", "A33"),
             "delay in paying off credit in the past"),
    BaseFact("unemployed", ("employment",), _eq("employment", "A71"), "currently unemployed"),
    BaseFact("no_guarantor", ("other_debtors",), _eq("other_debtors", "A101"),
             "no guarantor or co-applicant"),
    BaseFact("no_property", ("property",), _eq("property", "A124"), "no known property"),
)

RULES: tuple[Rule, ...] = (
    Rule("R1", ("large_amount",), "large_exposure", "inference",
         "A credit amount above the limit is a large exposure."),
    Rule("R2", ("long_term",), "large_exposure", "inference",
         "A duration above the limit is a large exposure."),
    Rule("R3", ("high_installment_burden", "low_savings"), "repayment_strain", "inference",
         "A high installment burden with low savings indicates repayment strain."),
    Rule("R4", ("overdrawn_account", "low_savings"), "weak_liquidity", "inference",
         "An overdrawn account with low savings indicates weak liquidity."),
    Rule("R5", ("large_exposure", "no_guarantor"), "unsecured_exposure", "inference",
         "A large exposure without a guarantor is an unsecured exposure."),
    Rule("R6", ("unsecured_exposure", "weak_liquidity"), HARD_REJECT, "hard_reject",
         "An unsecured large exposure with weak liquidity may not be approved automatically."),
    Rule("R7", ("past_payment_delay", "repayment_strain", "overdrawn_account"), HARD_REJECT, "hard_reject",
         "Past payment delays with repayment strain and an overdrawn account may not be approved automatically."),
    Rule("R8", ("unemployed", "large_exposure"), REFER, "refer",
         "An unemployed applicant seeking a large exposure is referred for review."),
    Rule("R9", ("unsecured_exposure", "no_property"), REFER, "refer",
         "An unsecured large exposure with no known property is referred for review."),
    Rule("R10", ("weak_liquidity", "repayment_strain"), REFER, "refer",
         "Weak liquidity combined with repayment strain is referred for review."),
)


def rule_attributes(rule: Rule, rules=RULES, base=BASE_FACTS) -> set[str]:
    """All raw attributes a rule depends on, following chained premises back to base facts."""
    by_name = {b.name: b for b in base}
    producers: dict[str, list[Rule]] = {}
    for r in rules:
        producers.setdefault(r.conclusion, []).append(r)
    seen, stack, attrs = set(), list(rule.premises), set()
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        if f in by_name:
            attrs |= set(by_name[f].attributes)
        for r in producers.get(f, []):
            stack.extend(r.premises)
    return attrs


def check_no_protected_conditions(rules=RULES, base=BASE_FACTS) -> None:
    """No rule may use a protected attribute (directly or through a chain) as a condition."""
    protected = set(config.PROTECTED_ATTRIBUTES)
    for r in rules:
        used = rule_attributes(r, rules, base) & protected
        if used:
            raise AssertionError(f"rule {r.rule_id} depends on protected attributes {sorted(used)}")


check_no_protected_conditions()


# --------------------------------------------------------------------------- single record, with trace
def base_facts_of(record: dict, base=BASE_FACTS) -> set[str]:
    cols = {k: np.asarray([v]) for k, v in record.items()}
    return {b.name for b in base if bool(b.test(cols)[0])}


def forward_chain(record: dict, rules=RULES, base=BASE_FACTS):
    """Forward chaining to a fixed point for one application.

    Returns (facts, trace). trace is a list of dicts with keys pass, rule, premises,
    conclusion, new (whether the conclusion was not already known).
    """
    facts = base_facts_of(record, base)
    fired: set[str] = set()
    trace: list[dict] = []
    passes = 0
    changed = True
    while changed:                       # orchestration loop: until the fixed point
        changed = False
        passes += 1
        for r in rules:
            if r.rule_id in fired or not set(r.premises) <= facts:
                continue
            fired.add(r.rule_id)
            new = r.conclusion not in facts
            facts.add(r.conclusion)
            trace.append({"pass": passes, "rule": r.rule_id, "premises": list(r.premises),
                          "conclusion": r.conclusion, "new": new})
            changed = True
    return facts, trace


# --------------------------------------------------------------------------- vectorised over records
def forward_chain_batch(cols: dict, rules=RULES, base=BASE_FACTS):
    """Same algorithm, each fact held as a boolean array over records.

    Returns (facts, fired): dicts of boolean arrays keyed by fact name and rule id.
    """
    n = len(np.asarray(next(iter(cols.values()))))
    facts = {b.name: np.asarray(b.test(cols), dtype=bool) for b in base}
    fired = {r.rule_id: np.zeros(n, dtype=bool) for r in rules}
    changed = True
    while changed:                       # fixed point over rules (orchestration loop)
        changed = False
        for r in rules:
            ok = np.ones(n, dtype=bool)
            for p in r.premises:
                ok &= facts.get(p, np.zeros(n, dtype=bool))
            if (ok & ~fired[r.rule_id]).any():
                fired[r.rule_id] |= ok
                facts[r.conclusion] = facts.get(r.conclusion, np.zeros(n, dtype=bool)) | ok
                changed = True
    for r in rules:
        facts.setdefault(r.conclusion, np.zeros(n, dtype=bool))
    return facts, fired


def hard_reject_mask(cols: dict) -> np.ndarray:
    return forward_chain_batch(cols)[0][HARD_REJECT]


def rules_table() -> "pd.DataFrame":
    import pandas as pd
    rows = [{"rule": r.rule_id, "kind": r.kind,
             "if": " AND ".join(r.premises), "then": r.conclusion, "text": r.text,
             "attributes_used": ", ".join(sorted(rule_attributes(r)))} for r in RULES]
    return pd.DataFrame(rows)


def base_facts_table() -> "pd.DataFrame":
    import pandas as pd
    return pd.DataFrame([{"fact": b.name, "attributes": ", ".join(b.attributes), "definition": b.text}
                         for b in BASE_FACTS])


def firing_frequencies(df) -> "pd.DataFrame":
    import pandas as pd
    cols = {c: df[c].to_numpy() for c in df.columns}
    facts, fired = forward_chain_batch(cols)
    rows = [{"rule": r.rule_id, "kind": r.kind, "n_fired": int(fired[r.rule_id].sum()),
             "share_fired": float(fired[r.rule_id].mean())} for r in RULES]
    for outcome in (HARD_REJECT, REFER):
        rows.append({"rule": f"any {outcome}", "kind": "outcome", "n_fired": int(facts[outcome].sum()),
                     "share_fired": float(facts[outcome].mean())})
    return pd.DataFrame(rows)
