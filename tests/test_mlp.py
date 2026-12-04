import numpy as np
import pytest

import config
from credit_assistant import gradcheck, mlp


@pytest.fixture(scope="module")
def batch():
    rng = np.random.default_rng(config.SEED)
    X = rng.normal(size=(12, 7)); y = rng.integers(0, 2, 12).astype(float)
    return X, y, rng


@pytest.mark.parametrize("lam", [0.0, 1e-2])
def test_backprop_matches_central_differences(batch, lam):
    X, y, rng = batch
    P = mlp.init_params(7, 5, rng)
    res = gradcheck.compare(mlp.gradients(P, X, y, lam),
                            gradcheck.numerical_gradient(lambda q: mlp.loss(q, X, y, lam), P, 1e-5))
    for r in res.values():
        assert r["norm_rel_error"] < 1e-7
        assert r["max_rel_error"] < 1e-5


def test_xavier_bounds_and_seed(batch):
    a = mlp.init_params(10, 4, np.random.default_rng(1)); b = mlp.init_params(10, 4, np.random.default_rng(1))
    assert np.array_equal(a["W1"], b["W1"])
    assert np.abs(a["W1"]).max() <= np.sqrt(6 / 14) and np.all(a["b1"] == 0)


def test_mlp_learns_xor_which_a_linear_model_cannot():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 25, float); y = np.array([0, 1, 1, 0] * 25, float)
    m = mlp.MLP(n_hidden=4, lr=0.05, batch_size=16, max_epochs=400, patience=400, seed=0).fit(X, y, X, y)
    assert np.all((m.predict_proba(X[:4]) > 0.5) == np.array([0, 1, 1, 0], bool))


def test_early_stopping_restores_best_epoch():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 5)); y = rng.integers(0, 2, 60).astype(float)
    Xv = rng.normal(size=(30, 5)); yv = rng.integers(0, 2, 30).astype(float)   # pure noise: overfits fast
    m = mlp.MLP(n_hidden=16, lr=0.01, max_epochs=300, patience=10, seed=0).fit(X, y, Xv, yv)
    assert m.epochs_run_ == m.best_epoch_ + 10 or m.epochs_run_ == 300
    assert np.isclose(mlp.loss(m.params_, Xv, yv, 0.0), m.val_loss_history_[m.best_epoch_ - 1])
