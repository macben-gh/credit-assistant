import numpy as np
import pytest

from credit_assistant import data, rules
from credit_assistant.rules import HARD_REJECT, REFER, forward_chain, forward_chain_batch

CLEAN = {"checking_status": "A14", "duration": 12, "credit_history": "A32", "purpose": "A43",
         "credit_amount": 2000, "savings": "A64", "employment": "A73", "installment_rate": 2,
         "personal_status_sex": "A93", "other_debtors": "A101", "residence_since": 2,
         "property": "A121", "age": 35, "other_installment_plans": "A143", "housing": "A152",
         "existing_credits": 1, "job": "A173", "num_dependents": 1, "telephone": "A191",
         "foreign_worker": "A201"}


def rec(**kw):
    r = dict(CLEAN); r.update(kw); return r


def test_clean_record_fires_nothing():
    facts, trace = forward_chain(rec())
    assert trace == [] and facts == {"no_guarantor"}


def test_chained_hard_reject_R6_hand_trace():
    # base: large_amount, overdrawn_account, low_savings, no_guarantor
    # pass 1: R1 -> large_exposure, R4 -> weak_liquidity, R5 -> unsecured_exposure (uses R1's conclusion),
    #         R6 -> hard_reject (uses R4 and R5 conclusions)
    facts, trace = forward_chain(rec(credit_amount=9000, checking_status="A11", savings="A61"))
    assert [t["rule"] for t in trace] == ["R1", "R4", "R5", "R6"]
    assert HARD_REJECT in facts and REFER not in facts


def test_rule_order_independence_reaches_same_fixed_point():
    r = rec(credit_amount=9000, checking_status="A11", savings="A61")
    f1, _ = forward_chain(r)
    f2, t2 = forward_chain(r, rules=tuple(reversed(rules.RULES)))
    assert f1 == f2
    assert len({t["pass"] for t in t2}) > 1          # reversed order needs extra passes to chain


def test_hard_reject_R7_and_refer_R10():
    facts, trace = forward_chain(rec(credit_history="A33", installment_rate=4, savings="A61",
                                     checking_status="A11"))
    fired = [t["rule"] for t in trace]
    assert {"R3", "R4", "R7", "R10"} <= set(fired)
    assert HARD_REJECT in facts and REFER in facts


def test_refer_R8_without_hard_reject():
    facts, trace = forward_chain(rec(employment="A71", duration=48, other_debtors="A103"))
    assert [t["rule"] for t in trace] == ["R2", "R8"]
    assert REFER in facts and HARD_REJECT not in facts


def test_disjunction_second_rule_recorded_but_not_new():
    _, trace = forward_chain(rec(credit_amount=9000, duration=48, other_debtors="A103"))
    t = {x["rule"]: x for x in trace}
    assert t["R1"]["new"] and not t["R2"]["new"]


def test_guarantor_blocks_unsecured_exposure():
    facts, _ = forward_chain(rec(credit_amount=9000, checking_status="A11", savings="A61", other_debtors="A103"))
    assert "unsecured_exposure" not in facts and HARD_REJECT not in facts


def test_batch_matches_single_record_on_all_data():
    df = data.load_dataset()
    cols = {c: df[c].to_numpy() for c in data.FEATURES}
    facts_b, _ = forward_chain_batch(cols)
    for i in range(len(df)):
        f, _ = forward_chain(df.iloc[i][data.FEATURES].to_dict())
        assert (HARD_REJECT in f) == facts_b[HARD_REJECT][i]
        assert (REFER in f) == facts_b[REFER][i]


def test_protected_attributes_change_nothing():
    base = rec(credit_amount=9000, checking_status="A11", savings="A61")
    f0, _ = forward_chain(base)
    for kw in ({"age": 19}, {"personal_status_sex": "A92"}, {"foreign_worker": "A202"}):
        assert forward_chain(rec(credit_amount=9000, checking_status="A11", savings="A61", **kw))[0] == f0


def test_rule_using_protected_attribute_is_refused():
    bad_fact = rules.BaseFact("young", ("age",), lambda c: np.asarray(c["age"]) < 25, "young")
    bad_rule = rules.Rule("RX", ("young",), HARD_REJECT, "hard_reject", "illegal")
    with pytest.raises(AssertionError):
        rules.check_no_protected_conditions(rules.RULES + (bad_rule,), rules.BASE_FACTS + (bad_fact,))


def test_rule_base_requirements():
    kinds = [r.kind for r in rules.RULES]
    assert 6 <= len(rules.RULES) <= 10
    assert "hard_reject" in kinds and "refer" in kinds
    conclusions = {r.conclusion for r in rules.RULES}
    assert any(set(r.premises) & conclusions for r in rules.RULES)   # chained inference exists
