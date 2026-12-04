import numpy as np

from credit_assistant.timing import logistic_gradient_loop, logistic_gradient_vec


def test_gradient_hand_case():
    # X = [[1, 0], [0, 2]], y = [1, 0], w = 0, b = 0 -> p = 0.5 for both rows
    # r = [-0.5, 0.5]; grad_w = X^T r / 2 = [-0.25, 0.5]; grad_b = 0; lam * w = 0
    X = np.array([[1.0, 0.0], [0.0, 2.0]])
    y = np.array([1.0, 0.0])
    gw, gb = logistic_gradient_vec(X, y, np.zeros(2), 0.0, 0.1)
    assert np.allclose(gw, [-0.25, 0.5]) and gb == 0.0
    gl, gbl = logistic_gradient_loop(X.tolist(), y.tolist(), [0.0, 0.0], 0.0, 0.1)
    assert np.allclose(gl, gw) and gbl == gb


def test_loop_equals_vector_random():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 7)); y = rng.integers(0, 2, 50).astype(float); w = rng.normal(size=7)
    a, ab = logistic_gradient_vec(X, y, w, 0.3, 0.05)
    b, bb = logistic_gradient_loop(X.tolist(), y.tolist(), w.tolist(), 0.3, 0.05)
    assert np.allclose(a, b) and np.isclose(ab, bb)
