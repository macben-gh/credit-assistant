"""Week 2 and integration: the screening agent's perceive, reason, act loop.

perceive  parse and validate the application against the code-book and the
          training ranges (sensors);
reason    forward-chain the policy rules, score risk with the selected model, apply
          the cost-minimising threshold, and if a rejection is proposed search for a
          counterfactual (A*);
act       output the decision and plain-language explanation and append a JSON-lines
          audit entry (actuators).

Guardrails (each tested in tests/test_agent.py)
 1. No automated final rejection: the only outputs are APPROVE and REFER-TO-HUMAN; a
    proposed rejection is referred with the risk score, fired rules and counterfactual.
 2. Input validation: a missing attribute, a code outside the code-book, a category not
    seen in training, a non-integer numerical value or one outside the training range
    makes the agent abstain and refer.
 3. Protected attributes are frozen in every counterfactual: the search refuses any
    action on them, and the agent re-checks the counterfactual record with an assertion.
 4. (Optional) Uncertainty band: a risk score within +/- band of the threshold is referred.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config
from credit_assistant import rules as rules_mod
from credit_assistant import search
from credit_assistant.data import CATEGORICAL, CODEBOOK, FEATURES, NUMERICAL

APPROVE, REFER = "APPROVE", "REFER-TO-HUMAN"
ALLOWED_DECISIONS = (APPROVE, REFER)
RULE_TEXT = {r.rule_id: r.text for r in rules_mod.RULES}


@dataclass
class Decision:
    audit_id: str
    decision: str                       # APPROVE | REFER-TO-HUMAN
    proposed_outcome: str               # approve | reject | review | abstain
    p_bad: float | None                 # model risk score (sigmoid output)
    threshold: float
    model: str
    fired_rules: list = field(default_factory=list)
    referral_reasons: list = field(default_factory=list)
    validation_errors: list = field(default_factory=list)
    counterfactual: dict | None = None
    explanation: str = ""


class ScreeningAgent:
    def __init__(self, scorer, threshold: float, input_ranges: dict, input_categories: dict,
                 band: float = 0.01, audit_path: Path | None = None, algorithm: str = "astar",
                 cost_cap: float = config.SEARCH_COST_CAP, node_cap: int = config.SEARCH_NODE_CAP,
                 actions=search.ACTIONS, model_id: str | None = None):
        self.scorer, self.threshold, self.band = scorer, float(threshold), float(band)
        self.ranges = {k: (float(v[0]), float(v[1])) for k, v in input_ranges.items()}
        self.categories = {k: set(v) for k, v in input_categories.items()}
        self.audit_path = Path(audit_path) if audit_path else None
        self.algorithm, self.cost_cap, self.node_cap, self.actions = algorithm, cost_cap, node_cap, actions
        self.model_id = model_id or scorer.name
        self._seq = 0

    @classmethod
    def from_saved(cls, payload: dict, **kw) -> "ScreeningAgent":
        return cls(payload["scorer"], payload["threshold"], payload["input_ranges"],
                   payload["input_categories"], model_id=payload["meta"].get("model_id"), **kw)

    # ------------------------------------------------------------------ perceive
    def perceive(self, application: dict) -> tuple[dict, list[str]]:
        record, errors = {}, []
        for a in FEATURES:
            if a not in application or application[a] is None:
                errors.append(f"{a}: missing")
                continue
            v = application[a]
            v = v.item() if hasattr(v, "item") else v
            if a in CATEGORICAL:
                v = str(v)
                if v not in CODEBOOK[a]:
                    errors.append(f"{a}: code {v!r} is not in the code-book")
                elif v not in self.categories[a]:
                    errors.append(f"{a}: code {v!r} ({CODEBOOK[a][v]}) was not seen in training")
            else:
                if isinstance(v, bool) or not float(v).is_integer():
                    errors.append(f"{a}: {v!r} is not an integer")
                else:
                    v = int(v)
                    lo, hi = self.ranges[a]
                    if not lo <= v <= hi:
                        errors.append(f"{a}: {v} is outside the training range [{lo:g}, {hi:g}]")
            record[a] = v
        return record, errors

    # ------------------------------------------------------------------ reason
    def reason(self, record: dict) -> dict:
        facts, trace = rules_mod.forward_chain(record)
        cols = {k: np.asarray([v]) for k, v in record.items()}
        p = float(self.scorer.proba_cols(cols)[0])
        hard = rules_mod.HARD_REJECT in facts
        review = rules_mod.REFER in facts
        propose_reject = (p > self.threshold) or hard
        in_band = abs(p - self.threshold) <= self.band
        cf = None
        if propose_reject:
            res = search.counterfactual_search(record, self.scorer, self.threshold, self.algorithm,
                                               self.cost_cap, self.node_cap, self.actions)
            if res.found:                                   # guardrail 3, re-checked here
                modified = dict(record); modified.update({k: v[1] for k, v in res.changes.items()})
                for a in config.PROTECTED_ATTRIBUTES:
                    assert modified[a] == record[a], f"guardrail: protected attribute {a} changed"
            cf = {"found": res.found, "status": res.status, "cost": res.cost, "actions": res.actions,
                  "changes": {k: [v[0], v[1]] for k, v in res.changes.items()},
                  "p_final": None if not res.found else res.p_final,
                  "nodes_expanded": res.nodes_expanded, "text": search.describe(res)}
        return {"p": p, "facts": facts, "trace": trace, "hard": hard, "review": review,
                "propose_reject": propose_reject, "in_band": in_band, "cf": cf}

    # ------------------------------------------------------------------ act
    def _audit_id(self, application: dict) -> str:
        self._seq += 1
        blob = json.dumps({k: (application[k].item() if hasattr(application.get(k), "item") else application.get(k))
                           for k in sorted(application)}, sort_keys=True, default=str)
        return hashlib.sha256(f"{self.model_id}|{self._seq}|{blob}".encode()).hexdigest()[:16]

    def act(self, application, record, errors, r) -> Decision:
        aid = self._audit_id(application)
        if errors:
            d = Decision(aid, REFER, "abstain", None, self.threshold, self.model_id,
                         referral_reasons=["input validation failed: the agent abstains"],
                         validation_errors=errors)
            d.explanation = ("REFER-TO-HUMAN. The application could not be screened automatically because "
                             + "; ".join(errors) + ". A human reviewer must assess it.")
        else:
            reasons = []
            hard_rules = [t["rule"] for t in r["trace"] if t["conclusion"] == rules_mod.HARD_REJECT]
            review_rules = [t["rule"] for t in r["trace"] if t["conclusion"] == rules_mod.REFER]
            if r["p"] > self.threshold:
                reasons.append(f"proposed rejection: risk score {r['p']:.4f} is above the threshold {self.threshold:.2f}")
            if hard_rules:
                reasons.append("proposed rejection: hard-reject policy rule " + ", ".join(hard_rules))
            if review_rules:
                reasons.append("policy rule requires review: " + ", ".join(review_rules))
            if r["in_band"]:
                reasons.append(f"risk score within +/-{self.band:g} of the threshold (uncertainty band)")
            decision = REFER if reasons else APPROVE
            proposed = "reject" if r["propose_reject"] else ("review" if reasons else "approve")
            d = Decision(aid, decision, proposed, r["p"], self.threshold, self.model_id,
                         fired_rules=r["trace"], referral_reasons=reasons, counterfactual=r["cf"])
            d.explanation = self._explain(d)
        assert d.decision in ALLOWED_DECISIONS, "guardrail: no automated final rejection"
        self._write_audit(application, d)
        return d

    def _explain(self, d: Decision) -> str:
        parts = [f"{d.decision}" + (" with a proposed rejection." if d.proposed_outcome == "reject" else ".")]
        parts.append(f"Risk score from the {self.scorer.name.replace('_', ' ')} model: {d.p_bad:.4f} "
                     f"(threshold {d.threshold:.2f}; the score ranks applicants but is not a calibrated probability).")
        fired = [t for t in d.fired_rules if t["conclusion"] in (rules_mod.HARD_REJECT, rules_mod.REFER)]
        if fired:
            parts.append("Policy rules: " + " ".join(f"{t['rule']}: {RULE_TEXT[t['rule']]}" for t in fired))
        if d.referral_reasons:
            parts.append("Referred because: " + "; ".join(d.referral_reasons) + ".")
        else:
            parts.append("The risk score is below the threshold and no policy rule requires review.")
        if d.counterfactual:
            parts.append("Counterfactual: " + d.counterfactual["text"])
        return " ".join(parts)

    def _write_audit(self, application, d: Decision) -> None:
        if not self.audit_path:
            return
        entry = {"audit_id": d.audit_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "input": {k: (v.item() if hasattr(v, "item") else v) for k, v in application.items()
                           if k in FEATURES},
                 **{k: v for k, v in asdict(d).items() if k != "audit_id"}}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    # ------------------------------------------------------------------ the loop
    def screen(self, application: dict) -> Decision:
        record, errors = self.perceive(application)
        r = None if errors else self.reason(record)
        return self.act(application, record, errors, r)

    def screen_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for idx, row in df.iterrows():                      # one episode per application
            d = self.screen(row[FEATURES].to_dict())
            cf = d.counterfactual or {}
            rows.append({"row": idx, "audit_id": d.audit_id, "decision": d.decision,
                         "proposed_outcome": d.proposed_outcome, "p_bad": d.p_bad, "threshold": d.threshold,
                         "fired_rules": "+".join(t["rule"] for t in d.fired_rules),
                         "referral_reasons": " | ".join(d.referral_reasons),
                         "validation_errors": " | ".join(d.validation_errors),
                         "cf_found": cf.get("found"), "cf_status": cf.get("status"), "cf_cost": cf.get("cost"),
                         "cf_n_changed": len(cf.get("changes", {})) if cf else None,
                         "cf_changes": json.dumps(cf.get("changes")) if cf else None,
                         "cf_p_final": cf.get("p_final"), "explanation": d.explanation})
        return pd.DataFrame(rows)


def input_spec(train: pd.DataFrame) -> tuple[dict, dict]:
    """Training ranges for numerical attributes and training categories (all 20 attributes)."""
    ranges = {a: [float(train[a].min()), float(train[a].max())] for a in NUMERICAL}
    cats = {a: sorted(set(train[a])) for a in CATEGORICAL}
    return ranges, cats
