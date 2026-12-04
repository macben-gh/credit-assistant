"""Counterfactual search tests: hand-traced toy cases and checks on the real model."""
from types import SimpleNamespace

import numpy as np
import pytest

import config
from credit_assistant import data, search
from credit_assistant.naive_bayes import fit_naive_bayes


class ToyScorer:
    """Additive toy model: z = bias + amount/500 + duration/6 - 5 * [guarantor]. Threshold 0.5 -> z* = 0."""
    additive = True

    def __init__(self, bias):
        self.bias = bias
        self.pipeline = SimpleNamespace(numerical=["credit_amount", "duration"], train_max_=np.array([5000, 60]))

    def attribute_term(self, attr, values):
        v = np.atleast_1d(values)
        if attr == "credit_amount":
            return v.astype(float) / 500
        if attr == "duration":
            return v.astype(float) / 6
        if attr == "other_debtors":
            return np.where(v == "A103", -5.0, 0.0)
        return np.zeros(len(v))

    def logit_cols(self, cols):
        return self.bias + sum(self.attribute_term(a, cols[a]) for a in ("credit_amount", "duration", "other_debtors"))


def no_rules(cols):
    return np.zeros(len(cols["credit_amount"]), dtype=bool)


BASE = {"checking_status": "A14", "duration": 12, "credit_history": "A32", "purpose": "A43",
        "credit_amount": 3000, "savings": "A64", "employment": "A75", "installment_rate": 1,
        "personal_status_sex": "A92", "other_debtors": "A101", "residence_since": 2, "property": "A121",
        "age": 22, "other_installment_plans": "A143", "housing": "A152", "existing_credits": 1,
        "job": "A173", "num_dependents": 1, "telephone": "A191", "foreign_worker": "A201"}


@pytest.mark.parametrize("alg", ["ucs", "astar"])
def test_hand_case_1_guarantor_beats_many_small_steps(alg):
    # z(start) = -3.5 + 3000/500 + 12/6 = 4.5 ; goal needs z <= 0, i.e. a total drop of 4.5.
    # Options: amount steps drop 1 per cost 1 (at most 5 steps, floor 250 DM), one duration step
    # (12 -> 6) drops 1 per cost 1 (6 -> 0 is below the 4-month floor), guarantor drops 5 for cost 4.
    # Five unit steps cost 5; the guarantor alone costs 4 -> optimum is [add_guarantor], cost 4.
    # A*: r = max(1/1, 1/1, 5/4) = 1.25, h(start) = 4.5 / 1.25 = 3.6 <= 4 (admissible).
    res = search.counterfactual_search(BASE, ToyScorer(-3.5), 0.5, alg, hard_reject=no_rules)
    assert res.found and res.cost == 4 and res.actions == ["add_guarantor"]
    assert res.changes == {"other_debtors": ("A101", "A103")}


def test_hand_case_1_heuristic_value():
    assert search.max_drop_per_cost(ToyScorer(-3.5), BASE) == 1.25


@pytest.mark.parametrize("alg", ["ucs", "astar"])
def test_hand_case_2_range_floors_respected(alg):
    # amount 700 DM: 700 - 500 = 200 < 250, so no amount step; duration 6: 6 - 6 = 0 < 4, so no
    # duration step. With bias -2.3: z = -2.3 + 700/500 + 6/6 = 0.1 > 0.
    # Only the guarantor helps -> [add_guarantor], cost 4.
    r = dict(BASE, credit_amount=700, duration=6)
    res = search.counterfactual_search(r, ToyScorer(-2.3), 0.5, alg, hard_reject=no_rules)
    assert res.found and res.cost == 4 and res.actions == ["add_guarantor"]


@pytest.mark.parametrize("alg", ["ucs", "astar"])
def test_failure_within_budget_is_reported(alg):
    r = dict(BASE, other_debtors="A103")        # guarantor already present: only unit steps remain
    res = search.counterfactual_search(r, ToyScorer(20.0), 0.5, alg, hard_reject=no_rules)
    assert not res.found and res.status == "exhausted_within_cost_cap"
    assert "No counterfactual was found within budget" in search.describe(res)


def test_node_cap_is_reported():
    r = dict(BASE, other_debtors="A103")
    res = search.counterfactual_search(r, ToyScorer(20.0), 0.5, "ucs", hard_reject=no_rules, node_cap=5)
    assert res.status == "node_cap" and res.nodes_expanded == 5


def test_hard_reject_rule_blocks_goal():
    # model would approve after the guarantor, but a rule that always fires keeps blocking
    always = lambda cols: np.ones(len(cols["credit_amount"]), dtype=bool)
    res = search.counterfactual_search(BASE, ToyScorer(-3.5), 0.5, "ucs", hard_reject=always)
    assert not res.found


def test_already_approved():
    res = search.counterfactual_search(BASE, ToyScorer(-100.0), 0.5, "astar", hard_reject=no_rules)
    assert res.status == "already_approved" and res.cost == 0


def test_no_actions_on_immutable_or_protected_attributes():
    touched = {a.attribute for a in search.ACTIONS}
    assert not touched & set(search.IMMUTABLE)
    assert not touched & set(config.PROTECTED_ATTRIBUTES)


def test_employment_only_increases():
    order = ["A71", "A72", "A73", "A74", "A75"]
    act = next(a for a in search.ACTIONS if a.name == "raise_employment")
    for k, v in act.transitions.items():
        assert order.index(v) == order.index(k) + 1


@pytest.fixture(scope="module")
def nb_setup():
    df = data.load_dataset(); s = data.load_splits(config.SEED)
    tr, va = df.iloc[s["train"]], df.iloc[s["val"]]
    sc = fit_naive_bayes(tr, tr.y.to_numpy())
    p = sc.model.predict_proba(sc.pipeline.discretise(va))
    return sc, va[p > 0.15]


def test_astar_equals_ucs_and_protected_frozen_on_real_model(nb_setup):
    sc, rejected = nb_setup
    for i in range(12):
        rec = rejected.iloc[i][data.FEATURES].to_dict()
        a = search.counterfactual_search(rec, sc, 0.15, "astar")
        u = search.counterfactual_search(rec, sc, 0.15, "ucs")
        assert a.found == u.found and a.cost == u.cost
        assert a.nodes_expanded <= u.nodes_expanded
        if a.found:
            assert not set(a.changes) & set(config.PROTECTED_ATTRIBUTES)
            # goal re-checked independently: modified record is approved by the model
            mod = dict(rec); mod.update({k: v[1] for k, v in a.changes.items()})
            cols = {k: np.asarray([v]) for k, v in mod.items()}
            assert sc.proba_cols(cols)[0] <= 0.15


def test_heuristic_admissible_on_real_model(nb_setup):
    sc, rejected = nb_setup
    z_star = np.log(0.15 / 0.85)
    for i in range(12):
        rec = rejected.iloc[i][data.FEATURES].to_dict()
        u = search.counterfactual_search(rec, sc, 0.15, "ucs")
        if u.found:
            z = sc.logit_cols({k: np.asarray([v]) for k, v in rec.items()})[0]
            r = search.max_drop_per_cost(sc, rec)
            assert max(0.0, z - z_star) / r <= u.cost + 1e-9
