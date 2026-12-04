"""Integration tests: the agent loop and each guardrail fires on a crafted input."""
import json

import numpy as np
import pytest

import config
from credit_assistant import agent as agent_mod, data, persistence, search
from credit_assistant.agent import APPROVE, REFER, ScreeningAgent, input_spec
from credit_assistant.logistic import fit_logistic


@pytest.fixture(scope="module")
def built():
    df = data.load_dataset(); s = data.load_splits(config.SEED)
    tr, va = df.iloc[s["train"]], df.iloc[s["val"]]
    sc = fit_logistic(tr, tr.y.to_numpy(), lam=1.0, max_epochs=100_000)
    ranges, cats = input_spec(tr)
    return df, tr, va, sc, ranges, cats


@pytest.fixture
def agent(built, tmp_path):
    _, _, _, sc, ranges, cats = built
    return ScreeningAgent(sc, 0.30, ranges, cats, band=0.01, audit_path=tmp_path / "audit.jsonl")


def app_of(df, i):
    return df.iloc[i][data.FEATURES].to_dict()


def risky(base):
    a = dict(base)
    a.update(checking_status="A11", savings="A61", credit_amount=9000, duration=48, other_debtors="A101",
             installment_rate=4, credit_history="A32", employment="A73")
    return a


# ---------------------------------------------------------------- guardrail 1
def test_guardrail1_rejection_becomes_referral_with_evidence(agent, built):
    df = built[0]
    d = agent.screen(risky(app_of(df, 0)))
    assert d.decision == REFER and d.proposed_outcome == "reject"
    assert d.p_bad is not None and d.fired_rules and d.counterfactual is not None
    assert "hard-reject" in " ".join(d.referral_reasons)          # R6 fires on this crafted record


def test_guardrail1_no_output_is_ever_reject(agent, built):
    df = built[0]
    out = agent.screen_batch(df.iloc[:150])
    assert set(out.decision) <= {APPROVE, REFER}
    assert (out[out.proposed_outcome == "reject"].decision == REFER).all()


# ---------------------------------------------------------------- guardrail 2
@pytest.mark.parametrize("edit, expect", [
    ({"savings": "A69"}, "not in the code-book"),
    ({"duration": 120}, "outside the training range"),
    ({"credit_amount": 50}, "outside the training range"),
    ({"age": 2.5}, "not an integer"),
    ({"purpose": "A47"}, "not seen in training"),
])
def test_guardrail2_invalid_input_abstains(agent, built, edit, expect):
    a = app_of(built[0], 0); a.update(edit)
    d = agent.screen(a)
    assert d.decision == REFER and d.proposed_outcome == "abstain" and d.p_bad is None
    assert any(expect in e for e in d.validation_errors)


def test_guardrail2_missing_attribute_abstains(agent, built):
    a = app_of(built[0], 0); del a["housing"]
    d = agent.screen(a)
    assert d.proposed_outcome == "abstain" and "housing: missing" in d.validation_errors


# ---------------------------------------------------------------- guardrail 3
def test_guardrail3_search_refuses_action_on_protected_attribute(built):
    _, tr, _, sc, _, _ = built
    evil = search.ACTIONS + (search.Action("make_older", "age", 1, step=+5, lower=19),)
    with pytest.raises(AssertionError, match="protected"):
        search.counterfactual_search(risky(app_of(tr, 0)), sc, 0.30, "astar", actions=evil)


def test_guardrail3_counterfactuals_never_change_protected(agent, built):
    _, _, va, _, _, _ = built
    out = agent.screen_batch(va)
    for ch in out.cf_changes.dropna():
        assert not set(json.loads(ch)) & set(config.PROTECTED_ATTRIBUTES)


# ---------------------------------------------------------------- guardrail 4 (optional band)
def test_guardrail4_uncertainty_band_refers(built):
    df, _, _, sc, ranges, cats = built
    a = app_of(df, 0)
    p = float(sc.proba_cols({k: np.asarray([v]) for k, v in a.items()})[0])
    ag = ScreeningAgent(sc, p - 0.005, ranges, cats, band=0.01)     # score just above threshold
    d = ag.screen(a)
    assert d.decision == REFER and any("uncertainty band" in r for r in d.referral_reasons)
    ag2 = ScreeningAgent(sc, p + 0.005, ranges, cats, band=0.01)    # just below: still referred
    assert ag2.screen(a).decision == REFER


def test_clear_approval(agent, built):
    _, _, va, sc, _, _ = built
    p = sc.proba_cols(sc.pipeline.cols(va))
    d = agent.screen(va.iloc[int(np.argmin(p))][data.FEATURES].to_dict())   # lowest-risk applicant
    assert d.decision == APPROVE and d.proposed_outcome == "approve"
    assert d.counterfactual is None and d.referral_reasons == []


# ---------------------------------------------------------------- audit log and persistence
def test_audit_log_written_and_ids_unique(agent, built):
    df = built[0]
    for i in range(5):
        agent.screen(app_of(df, i))
    agent.screen(app_of(df, 0))                                     # same applicant again: new id
    lines = [json.loads(l) for l in agent.audit_path.read_text().splitlines()]
    assert len(lines) == 6 and len({l["audit_id"] for l in lines}) == 6
    assert {"input", "decision", "p_bad", "fired_rules", "counterfactual", "timestamp_utc"} <= set(lines[0])


def test_saved_model_round_trip(built, tmp_path):
    df, _, va, sc, ranges, cats = built
    path = tmp_path / "m.json"
    persistence.save_agent_model(path, sc, 0.30, ranges, cats, {"model_id": "lr"})
    loaded = persistence.load_agent_model(path)
    cols = sc.pipeline.cols(va)
    assert np.allclose(loaded["scorer"].proba_cols(cols), sc.proba_cols(cols), atol=0, rtol=1e-12)
    a, b = ScreeningAgent.from_saved(loaded), ScreeningAgent(sc, 0.30, ranges, cats, model_id="lr")
    assert a.screen(app_of(df, 3)).decision == b.screen(app_of(df, 3)).decision
