"""Week 1: loop-versus-vector timing on real project steps.

Two steps are timed, each implemented once with pure Python loops and once in
vectorised NumPy; np.allclose must hold before anything is timed.

1. encode: transform all 1,000 records (standardise 7 numerical attributes,
   one-hot encode 13 categorical ones) with a Pipeline fitted on training rows.
2. gradient: the L2-regularised logistic-regression gradient over the 600
   training rows (bias not regularised), at a fixed seeded weight vector.
"""
from __future__ import annotations

import math
import timeit

import numpy as np
import pandas as pd

import config
from credit_assistant.pipeline import Pipeline


def time_callable(fn, repeats: int, number: int) -> np.ndarray:
    """Seconds per call for each of `repeats` timeit runs of `number` calls."""
    return np.asarray(timeit.repeat(fn, repeat=repeats, number=number)) / number


# ----------------------------------------------------------------------------- gradient
def logistic_gradient_vec(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lam: float):
    p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
    r = p - y
    return X.T @ r / len(y) + lam * w, r.mean()


def logistic_gradient_loop(X: list, y: list, w: list, b: float, lam: float):
    n, d = len(X), len(w)
    gw = [0.0] * d
    gb = 0.0
    for i in range(n):
        z = b
        xi = X[i]
        for j in range(d):
            z += xi[j] * w[j]
        r = 1.0 / (1.0 + math.exp(-z)) - y[i]
        for j in range(d):
            gw[j] += r * xi[j]
        gb += r
    return [gw[j] / n + lam * w[j] for j in range(d)], gb / n


# ----------------------------------------------------------------------------- driver
def _row(step, impl, n, shape, repeats, number, t):
    return {"step": step, "implementation": impl, "n_records": n, "output_shape": shape,
            "repeats": repeats, "calls_per_repeat": number,
            "mean_ms_per_call": t.mean() * 1e3, "sd_ms_per_call": t.std(ddof=1) * 1e3}


def loop_vs_vector(df: pd.DataFrame, train_idx: np.ndarray, seed: int = config.SEED,
                   repeats: int = config.TIMING_REPEATS) -> tuple[pd.DataFrame, dict]:
    rows, info = [], {}
    pipe = Pipeline().fit(df.iloc[train_idx])

    # 1. encode all records
    x_loop = pipe.transform_loop(df)
    x_vec = pipe.transform(df)
    ok = bool(x_loop.shape == x_vec.shape and np.allclose(x_loop, x_vec))
    if not ok:
        raise AssertionError("encode: loop and vectorised results disagree")
    t_l = time_callable(lambda: pipe.transform_loop(df), repeats, 5)
    t_v = time_callable(lambda: pipe.transform(df), repeats, 50)
    rows += [_row("encode (standardise + one-hot)", "pure Python loops", len(df), str(x_loop.shape), repeats, 5, t_l),
             _row("encode (standardise + one-hot)", "vectorised NumPy", len(df), str(x_vec.shape), repeats, 50, t_v)]
    info["encode"] = {"allclose": ok, "max_abs_diff": float(np.abs(x_loop - x_vec).max()),
                      "speedup_mean": float(t_l.mean() / t_v.mean())}

    # 2. logistic-regression gradient on the training rows
    X = pipe.transform(df.iloc[train_idx])
    y = df["y"].to_numpy(dtype=np.float64)[train_idx]
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.1, size=X.shape[1])
    b, lam = 0.0, 1e-2
    Xl, yl, wl = X.tolist(), y.tolist(), w.tolist()
    gw_l, gb_l = logistic_gradient_loop(Xl, yl, wl, b, lam)
    gw_v, gb_v = logistic_gradient_vec(X, y, w, b, lam)
    ok = bool(np.allclose(gw_l, gw_v) and np.isclose(gb_l, gb_v))
    if not ok:
        raise AssertionError("gradient: loop and vectorised results disagree")
    t_l = time_callable(lambda: logistic_gradient_loop(Xl, yl, wl, b, lam), repeats, 5)
    t_v = time_callable(lambda: logistic_gradient_vec(X, y, w, b, lam), repeats, 500)
    shape = f"({X.shape[1] + 1},)"
    rows += [_row("logistic-regression gradient", "pure Python loops", len(y), shape, repeats, 5, t_l),
             _row("logistic-regression gradient", "vectorised NumPy", len(y), shape, repeats, 500, t_v)]
    info["gradient"] = {"allclose": ok,
                        "max_abs_diff": float(max(np.abs(np.asarray(gw_l) - gw_v).max(), abs(gb_l - gb_v))),
                        "speedup_mean": float(t_l.mean() / t_v.mean())}
    return pd.DataFrame(rows), info
