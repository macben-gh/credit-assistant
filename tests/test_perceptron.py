import numpy as np

from credit_assistant.perceptron import Perceptron, lp_separable


def test_separable_toy_reaches_zero_errors_and_lp_agrees():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2)); y = (X[:, 0] + 2 * X[:, 1] > 0.3).astype(int)
    p = Perceptron(max_epochs=500, seed=1).fit(X, y)
    assert p.separated_epoch_ is not None and p.train_errors_ == 0
    assert lp_separable(X, y)["separable"]


def test_xor_not_separable_by_either_test():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float); y = np.array([0, 1, 1, 0])
    p = Perceptron(max_epochs=200, seed=1).fit(X, y)
    assert p.separated_epoch_ is None and p.errors_per_epoch_.min() > 0
    assert not lp_separable(X, y)["separable"]


def test_hand_traced_update():
    # one point x = [2], y = +1 (bad); w = 0, b = 0 -> mistake (0 <= 0) -> w = [2], b = 1; then correct.
    p = Perceptron(max_epochs=5, pocket=False, seed=0).fit(np.array([[2.0]]), np.array([1]))
    assert np.allclose(p.w_, [2.0]) and p.b_ == 1.0 and p.separated_epoch_ == 1


def test_pocket_keeps_best_and_seeded_reproducible():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 3)); y = rng.integers(0, 2, 80)
    a = Perceptron(max_epochs=50, seed=7).fit(X, y)
    b = Perceptron(max_epochs=50, seed=7).fit(X, y)
    assert np.array_equal(a.w_, b.w_)
    assert a.train_errors_ == a.errors_per_epoch_.min()
    assert int(np.sum(np.where(y == 1, 1, -1) * a.score(X) <= 0)) == a.train_errors_
