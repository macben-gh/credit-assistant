"""Final evaluation helpers: bootstrap, group fairness metrics and counterfactual realism.

Bootstrap: B resamples of the n test rows (seeded). Each resample is held as a row of
a (B, n) multiplicity matrix W (how often each test row was drawn), so every count in
a metric is a matrix-vector product and all B resamples are computed at once.
Intervals are percentile 95% intervals; a resample in which a rate is undefined (for
example a group with no bad applicants) is left out of that interval (nan-aware).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from credit_assistant import metrics, search
from credit_assistant.data import CODEBOOK

GROUPINGS = {"age_group": ("under_25", "25_plus"), "sex": ("female", "male")}


def multiplicity_matrix(n: int, B: int = config.BOOTSTRAP_RESAMPLES, seed: int = config.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    flat = (idx + n * np.arange(B)[:, None]).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n).astype(np.float64)


def _rates(W, y, pred, mask):
    """Counts-based metrics for rows selected by mask; W is (B, n) or (1, n)."""
    m = mask.astype(np.float64)
    good, bad = m * (y == 0), m * (y == 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_g = W @ m
        fp, fn = W @ (good * (pred == 1)), W @ (bad * (pred == 0))
        tp, tn = W @ (bad * (pred == 1)), W @ (good * (pred == 0))
        return {"n": n_g, "approval_rate": (W @ (m * (pred == 0))) / n_g,
                "fpr": fp / (W @ good), "fnr": fn / (W @ bad),
                "expected_cost": (config.COST_FP * fp + config.COST_FN * fn) / n_g,
                "accuracy": (tp + tn) / n_g}


def _ci(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def overall_with_ci(y, pred, W) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    point = _rates(np.ones((1, len(y))), y, pred, np.ones(len(y), bool))
    boot = _rates(W, y, pred, np.ones(len(y), bool))
    out = {}
    for k in ("expected_cost", "accuracy"):
        lo, hi = _ci(boot[k])
        out[k] = float(point[k][0]); out[f"{k}_ci_low"] = lo; out[f"{k}_ci_high"] = hi
    return out


def group_table(y, pred, groups: pd.DataFrame, W) -> pd.DataFrame:
    """Per-group metrics and between-group differences with bootstrap 95% intervals."""
    y, pred = np.asarray(y), np.asarray(pred)
    one = np.ones((1, len(y)))
    rows = []
    for attr, (ga, gb) in GROUPINGS.items():
        g = groups[attr].to_numpy()
        ma, mb = g == ga, g == gb
        pa, pb = _rates(one, y, pred, ma), _rates(one, y, pred, mb)
        ba, bb = _rates(W, y, pred, ma), _rates(W, y, pred, mb)
        for name, msk, p, b in ((ga, ma, pa, ba), (gb, mb, pb, bb)):
            row = {"attribute": attr, "group": name, "n": int(msk.sum()),
                   "n_good": int((msk & (y == 0)).sum()), "n_bad": int((msk & (y == 1)).sum())}
            for k in ("approval_rate", "fpr", "fnr", "expected_cost"):
                lo, hi = _ci(b[k])
                row.update({k: float(p[k][0]), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
            rows.append(row)
        row = {"attribute": attr, "group": f"difference ({ga} - {gb})", "n": int(ma.sum() + mb.sum())}
        for k in ("approval_rate", "fpr", "fnr", "expected_cost"):
            lo, hi = _ci(ba[k] - bb[k])
            row.update({k: float(pa[k][0] - pb[k][0]), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- counterfactual realism
_LADDERS = {a.attribute: a for a in search.ACTIONS if a.transitions}


def _reachable(action, start, end) -> bool:
    v = start
    while v != end:
        v = action.transitions.get(v)
        if v is None:
            return False
    return True


def check_constraints(original: dict, changes: dict) -> dict:
    """Independent re-check of one counterfactual against every mutability and range rule."""
    mod = dict(original); mod.update({k: v[1] for k, v in changes.items()})
    protected_ok = all(mod[a] == original[a] for a in config.PROTECTED_ATTRIBUTES)
    immutable_ok = all(mod[a] == original[a] for a in search.IMMUTABLE)
    only_mutable = set(changes) <= set(search.MUTABLE)
    ranges_ok = (mod["credit_amount"] >= 250 and mod["duration"] >= 4 and mod["installment_rate"] >= 1
                 and mod["credit_amount"] <= original["credit_amount"] and mod["duration"] <= original["duration"]
                 and mod["installment_rate"] <= original["installment_rate"])
    ladders_ok = all(_reachable(_LADDERS[a], original[a], mod[a]) for a in _LADDERS if mod[a] != original[a])
    return {"protected_ok": protected_ok, "immutable_ok": immutable_ok, "only_mutable": only_mutable,
            "ranges_ok": ranges_ok, "ladders_ok": ladders_ok,
            "all_ok": protected_ok and immutable_ok and only_mutable and ranges_ok and ladders_ok}


def nearest_distances(Q: np.ndarray, R: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """Euclidean distance from each row of Q to its nearest row of R (vectorised)."""
    d2 = (Q ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None, :] - 2 * Q @ R.T
    d2 = np.maximum(d2, 0.0)
    if exclude_self:
        np.fill_diagonal(d2, np.inf)
    return np.sqrt(d2.min(axis=1))


def plain_change(attr, old, new) -> str:
    if attr == "credit_amount":
        return f"the loan from {int(old):,} DM to {int(new):,} DM"
    if attr == "duration":
        return f"the term from {int(old)} to {int(new)} months"
    if attr == "installment_rate":
        return f"the installment-rate category from {old} to {new}"
    names = {"savings": "savings", "checking_status": "the checking account", "other_debtors": "other debtors",
             "employment": "employment length"}
    return f"{names[attr]} from \"{CODEBOOK[attr][old]}\" to \"{CODEBOOK[attr][new]}\""
