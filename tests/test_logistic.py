import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SkLR   # reference comparison only

import config
from credit_assistant import data, gradcheck
from credit_assistant.logistic import LogisticRegression, fit_logistic, sigmoid


@pytest.fixture(scope="module")
def train():
    df = data.load_dataset(); s = data.load_splits(config.SEED)
    return df.iloc[s["train"]], df.iloc[s["val"]]


def test_sigmoid_stable_and_correct():
    z = np.array([-800.0, -1.0, 0.0, 1.0, 800.0])
    p = sigmoid(z)
    assert np.all(np.isfinite(p)) and p[2] == 0.5 and np.isclose(p[3], 1 / (1 + np.exp(-1)))


def test_hand_case_one_step():
    # X = [[1], [-1]], y = [1, 0], w = b = 0 -> p = 0.5, grad_w = ((-0.5)(1) + (0.5)(-1)) / 2 = -0.5, grad_b = 0
    m = LogisticRegression(lam=0.0, lr=1.0, max_epochs=1).fit(np.array([[1.0], [-1.0]]), np.array([1.0, 0.0]))
    assert np.allclose(m.w_, [0.5]) and m.b_ == 0.0
    assert np.isclose(m.loss_history_[0], np.log(2))


@pytest.mark.parametrize("lam", [0.0, 1e-2, 1.0])
def test_loss_decreases_monotonically(train, lam):
    tr, _ = train
    m = fit_logistic(tr, tr.y.to_numpy(), lam=lam, max_epochs=3000).model
    assert np.all(np.diff(m.loss_history_) <= 1e-15)


def test_analytic_gradient_matches_numerical(train):
    tr, _ = train
    sc = fit_logistic(tr, tr.y.to_numpy(), lam=0.1, max_epochs=5)
    X, y = sc.pipeline.transform(tr)[:20], tr.y.to_numpy(float)[:20]
    rng = np.random.default_rng(config.SEED)
    p = {"w": rng.normal(0, 0.3, X.shape[1]), "b": np.array([0.2])}
    m = sc.model
    gw, gb = m.gradient(X, y, p["w"], p["b"][0])
    num = gradcheck.numerical_gradient(lambda q: m.loss(X, y, q["w"], q["b"][0]), p)
    res = gradcheck.compare({"w": gw, "b": np.array([gb])}, num)
    assert all(r["norm_rel_error"] < 1e-7 for r in res.values())


def test_close_to_sklearn_reference(train):
    tr, va = train
    sc = fit_logistic(tr, tr.y.to_numpy(), lam=0.1, max_epochs=100_000)
    Xtr, Xva = sc.pipeline.transform(tr), sc.pipeline.transform(va)
    ref = SkLR(C=1.0 / (len(tr) * 0.1), tol=1e-10, max_iter=100_000).fit(Xtr, tr.y)
    assert sc.model.converged_
    assert np.abs(sc.model.predict_proba(Xva) - ref.predict_proba(Xva)[:, 1]).max() < 1e-4


def test_attribute_terms_are_additive(train):
    tr, va = train
    sc = fit_logistic(tr, tr.y.to_numpy(), lam=0.1, max_epochs=2000)
    rows = va.iloc[:5]
    total = sc.model.b_ + sum(sc.attribute_term(a, rows[a].to_numpy()) for a in sc.pipeline.attributes)
    assert np.allclose(total, sc.logit_cols(sc.pipeline.cols(rows)))
