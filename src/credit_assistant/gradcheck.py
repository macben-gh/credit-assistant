"""Week 7: gradient checking by central differences (float64).

For every parameter element theta_j:  g_num = (J(theta_j + eps) - J(theta_j - eps)) / (2 eps).
Reported per parameter tensor:
- max_rel_error: max over elements of |g_a - g_n| / max(|g_a|, |g_n|, 1e-12)
  (elements where both are below 1e-10 in magnitude are counted as exact matches);
- norm_rel_error: ||g_a - g_n|| / (||g_a|| + ||g_n||).
Rule of thumb from the brief: below 1e-7 is good; above 1e-5 indicates a bug.
The element loop is a verification procedure, not part of training or prediction.
"""
from __future__ import annotations

import numpy as np


def numerical_gradient(loss_fn, params: dict, eps: float = 1e-5) -> dict:
    num = {}
    for k, P in params.items():
        g = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + eps; jp = loss_fn(params)
            P[i] = old - eps; jm = loss_fn(params)
            P[i] = old
            g[i] = (jp - jm) / (2 * eps)
        num[k] = g
    return num


def compare(analytic: dict, numeric: dict) -> dict:
    out = {}
    for k in analytic:
        a, n = np.ravel(analytic[k]), np.ravel(numeric[k])
        denom = np.maximum(np.maximum(np.abs(a), np.abs(n)), 1e-12)
        rel = np.abs(a - n) / denom
        rel[(np.abs(a) < 1e-10) & (np.abs(n) < 1e-10)] = 0.0
        out[k] = {"shape": list(np.shape(analytic[k])), "n": int(a.size),
                  "max_rel_error": float(rel.max()),
                  "norm_rel_error": float(np.linalg.norm(a - n) / max(np.linalg.norm(a) + np.linalg.norm(n), 1e-300)),
                  "max_abs_error": float(np.abs(a - n).max())}
    return out
