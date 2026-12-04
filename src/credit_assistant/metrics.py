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
