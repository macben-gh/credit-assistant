import numpy as np

from credit_assistant import gradcheck


def test_numerical_gradient_of_quadratic():
    # J = sum(A**2) + 3*b  -> dJ/dA = 2A, dJ/db = 3
    p = {"A": np.array([[1.0, -2.0], [0.5, 3.0]]), "b": np.array([4.0])}
    num = gradcheck.numerical_gradient(lambda q: float(np.sum(q["A"] ** 2) + 3 * q["b"][0]), p)
    res = gradcheck.compare({"A": 2 * p["A"], "b": np.array([3.0])}, num)
    assert all(r["max_rel_error"] < 1e-9 for r in res.values())


def test_detects_a_wrong_gradient():
    p = {"A": np.array([1.0, 2.0])}
    num = gradcheck.numerical_gradient(lambda q: float(np.sum(q["A"] ** 2)), p)
    assert gradcheck.compare({"A": 2.1 * p["A"]}, num)["A"]["max_rel_error"] > 1e-2
