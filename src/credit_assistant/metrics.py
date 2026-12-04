"""Evaluation metrics written from first principles in NumPy.

Convention: y = 1 means bad (positive), y = 0 means good. A prediction of 1 means
the agent proposes rejection. Phase 1 holds the cost-matrix functions; AUC, group
metrics and the bootstrap are added in later phases.
"""
import numpy as np

import config


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """2x2 counts, rows = actual (good, bad), columns = predicted (good, bad)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    return np.bincount(2 * y_true + y_pred, minlength=4).reshape(2, 2)


def expected_cost(y_true, y_pred, cost_matrix=config.COST_MATRIX) -> float:
    """Mean cost per applicant: (C_FN * FN + C_FP * FP) / n."""
    cm = confusion_matrix(y_true, y_pred)
    return float((cm * np.asarray(cost_matrix)).sum() / cm.sum())


def bayes_threshold(cost_matrix=config.COST_MATRIX) -> float:
    """Reject when P(bad) > C_FP / (C_FP + C_FN): approving costs C_FN * p, rejecting costs C_FP * (1 - p)."""
    c = np.asarray(cost_matrix)
    return float(c[0, 1] / (c[0, 1] + c[1, 0]))


THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)   # 0.01 to 0.99


def predict_reject(p_bad, threshold: float) -> np.ndarray:
    """Propose rejection (1) when P(bad) > threshold, as in the cost-minimising rule."""
    return (np.asarray(p_bad) > threshold).astype(np.int64)


def threshold_sweep(y_true, scores, thresholds=THRESHOLD_GRID, cost_matrix=config.COST_MATRIX) -> np.ndarray:
    """Expected cost at every threshold, vectorised: returns an array aligned with thresholds."""
    y = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(scores)[None, :] > np.asarray(thresholds)[:, None]     # (T, n)
    c = np.asarray(cost_matrix)
    fp = (pred & (y == 0)).sum(axis=1)
    fn = (~pred & (y == 1)).sum(axis=1)
    return (c[0, 1] * fp + c[1, 0] * fn) / len(y)


def best_threshold(y_true, scores, thresholds=THRESHOLD_GRID) -> tuple[float, float]:
    """Threshold with the lowest expected cost (the smallest such threshold on ties)."""
    costs = threshold_sweep(y_true, scores, thresholds)
    i = int(np.argmin(costs))
    return float(np.asarray(thresholds)[i]), float(costs[i])


def auc(y_true, scores) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic with average ranks for ties."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    # average rank for tied scores
    _, first, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0                       # 1-based average rank per unique value
    ranks = np.empty_like(s)
    ranks[order] = np.repeat(avg, counts)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def classification_summary(y_true, p_bad, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    pred = predict_reject(p_bad, threshold)
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel()
    return {"threshold": float(threshold), "expected_cost": expected_cost(y, pred),
            "accuracy": float((tp + tn) / len(y)),
            "recall_bad": float(tp / (tp + fn)) if tp + fn else float("nan"),
            "precision_bad": float(tp / (tp + fp)) if tp + fp else float("nan"),
            "reject_rate": float(pred.mean()), "auc": auc(y, p_bad),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
