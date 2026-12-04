"""Model training and selection on one split, by validation expected cost only.

For each model family, every hyperparameter setting is trained on the training rows;
its decision threshold is the one that minimises expected cost on the validation rows;
the setting with the lowest validation expected cost is kept. The family with the
lowest validation expected cost becomes the agent's risk model (ties go to the more
transparent family, in the order of TRANSPARENCY). The test rows are never read here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from credit_assistant import metrics
from credit_assistant.logistic import fit_logistic
from credit_assistant.mlp import fit_mlp
from credit_assistant.naive_bayes import fit_naive_bayes
from credit_assistant.perceptron import fit_perceptron

GRIDS = {
    "naive_bayes": [{"n_bins": b} for b in (3, 5, 8)],
    "logistic_regression": [{"lam": l} for l in (0.0, 1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0)],
    "perceptron": [{"pocket": True, "max_epochs": 1000}],
    "mlp": [{"n_hidden": h, "lam": l} for h in (4, 8, 16) for l in (0.0, 1e-3, 1e-2)],
}
TRANSPARENCY = ("logistic_regression", "naive_bayes", "perceptron", "mlp")
PROBABILISTIC = ("naive_bayes", "logistic_regression", "mlp")
LR_MAX_EPOCHS = 100_000


def score_thresholds(scores) -> np.ndarray:
    """Candidate cut-offs for a raw score: below the minimum and every midpoint of sorted unique scores."""
    u = np.unique(scores)
    return np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2.0, [u[-1] + 1.0]])


def fit_one(family, cfg, tr, va, exclude, seed):
    y = tr.y.to_numpy()
    if family == "naive_bayes":
        return fit_naive_bayes(tr, y, exclude=exclude, **cfg)
    if family == "logistic_regression":
        return fit_logistic(tr, y, exclude=exclude, max_epochs=LR_MAX_EPOCHS, **cfg)
    if family == "perceptron":
        return fit_perceptron(tr, y, exclude=exclude, seed=seed, **cfg)
    if family == "mlp":
        return fit_mlp(tr, y, va, va.y.to_numpy(), exclude=exclude, seed=seed, **cfg)
    raise ValueError(family)


def risk_scores(family, scorer, df) -> np.ndarray:
    cols = scorer.pipeline.cols(df)
    return scorer.score_cols(cols) if family == "perceptron" else scorer.proba_cols(cols)


def select(df: pd.DataFrame, split: dict, exclude=(), seed: int = config.SEED) -> tuple[dict, pd.DataFrame]:
    tr, va = df.iloc[split["train"]], df.iloc[split["val"]]
    yv = va.y.to_numpy()
    best: dict = {}
    rows = []
    for family, grid in GRIDS.items():                  # orchestration: families and grid points
        for cfg in grid:
            sc = fit_one(family, cfg, tr, va, exclude, seed)
            s = risk_scores(family, sc, va)
            if family == "perceptron":
                t_opt, _ = metrics.best_threshold(yv, s, score_thresholds(s))
                kinds = (("validation_optimal", t_opt),)
            else:
                t_opt, _ = metrics.best_threshold(yv, s)
                kinds = (("theoretical_1/6", config.THEORETICAL_THRESHOLD), ("validation_optimal", t_opt))
            for kind, t in kinds:
                summ = metrics.classification_summary(yv, s, t)
                rows.append({"model": family, "config": repr(cfg), "threshold_kind": kind, **summ})
            cost = metrics.expected_cost(yv, metrics.predict_reject(s, t_opt))
            if family not in best or cost < best[family]["val_expected_cost"] - 1e-12:
                best[family] = {"config": cfg, "scorer": sc, "threshold": t_opt, "val_expected_cost": cost,
                                "val_scores": s}
    grid = pd.DataFrame(rows)
    ranked = sorted(best, key=lambda f: (round(best[f]["val_expected_cost"], 10), TRANSPARENCY.index(f)))
    best["_selected"] = ranked[0]
    return best, grid
