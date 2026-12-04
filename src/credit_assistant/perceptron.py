"""Week 6: Rosenblatt perceptron, pocket variant and linear-separability evidence.

Labels are mapped to {-1, +1} (+1 = bad). Each epoch visits the training rows in
a seeded random order; on a mistake (y_i (w.x_i + b) <= 0) the update is
w <- w + y_i x_i, b <- b + y_i. Learning rate 1 (scale-free for the perceptron).

Tracked per epoch: the number of updates made during the epoch, and the number of
training rows misclassified by the weights at the end of the epoch.

Pocket variant (Gallant, 1990): keeps the weights with the fewest end-of-epoch
training errors seen so far and returns those. Documented in the README.

The perceptron returns a score w.x + b, not a probability; its cut-off is chosen on
the validation set by expected cost.
"""
from __future__ import annotations

import numpy as np

from credit_assistant.pipeline import Pipeline


class Perceptron:
    def __init__(self, max_epochs: int = 1000, pocket: bool = True, seed: int = 42):
        self.max_epochs, self.pocket, self.seed = int(max_epochs), bool(pocket), int(seed)

    def fit(self, X, y01) -> "Perceptron":
        X = np.asarray(X, dtype=np.float64)
        y = np.where(np.asarray(y01) == 1, 1.0, -1.0)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        best = (np.inf, w.copy(), b)
        updates, errors = [], []
        self.separated_epoch_ = None
        for epoch in range(self.max_epochs):          # epoch loop
            k = 0
            for i in rng.permutation(n):              # Rosenblatt's online rule is sequential by definition
                if y[i] * (X[i] @ w + b) <= 0:
                    w = w + y[i] * X[i]
                    b = b + y[i]
                    k += 1
            e = int(np.sum(y * (X @ w + b) <= 0))     # end-of-epoch training errors (vectorised)
            updates.append(k); errors.append(e)
            if e < best[0]:
                best = (e, w.copy(), b)
            if e == 0:
                self.separated_epoch_ = epoch + 1
                break
        self.updates_per_epoch_ = np.asarray(updates)
        self.errors_per_epoch_ = np.asarray(errors)
        self.final_w_, self.final_b_ = w, b
        if self.pocket:
            self.w_, self.b_, self.train_errors_ = best[1], best[2], best[0]
        else:
            self.w_, self.b_, self.train_errors_ = w, b, errors[-1]
        return self

    def score(self, X):
        return np.asarray(X, dtype=np.float64) @ self.w_ + self.b_


class PerceptronScorer:
    name = "perceptron"
    additive = True

    def __init__(self, pipeline: Pipeline, model: Perceptron):
        self.pipeline, self.model = pipeline, model

    def score_cols(self, cols):
        return self.model.score(self.pipeline.transform_cols(cols))


def fit_perceptron(train_df, y_train, exclude=(), **kw) -> PerceptronScorer:
    pipe = Pipeline(exclude=exclude).fit(train_df)
    return PerceptronScorer(pipe, Perceptron(**kw).fit(pipe.transform(train_df), y_train))


def lp_separable(X, y01) -> dict:
    """Cross-check with linear programming (SciPy, allowed only as a cross-check).

    The data are strictly linearly separable iff there exist w, b with
    y_i (w.x_i + b) >= 1 for every i. Solved as a feasibility LP (zero objective).
    """
    from scipy.optimize import linprog
    X = np.asarray(X, dtype=np.float64)
    y = np.where(np.asarray(y01) == 1, 1.0, -1.0)
    n, d = X.shape
    A = -y[:, None] * np.hstack([X, np.ones((n, 1))])          # -(y_i [x_i, 1]) . [w, b] <= -1
    res = linprog(np.zeros(d + 1), A_ub=A, b_ub=-np.ones(n), bounds=[(None, None)] * (d + 1), method="highs")
    return {"status": int(res.status), "message": str(res.message), "separable": bool(res.status == 0)}
