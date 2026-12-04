"""Week 5: logistic regression trained by batch gradient descent, from first principles.

Objective (bias not regularised):
    J(w, b) = (1/n) sum_i [ log(1 + exp(z_i)) - y_i z_i ] + (lam / 2) ||w||^2,   z = Xw + b
which is binary cross-entropy written stably with logaddexp. Gradient:
    dJ/dw = X^T (sigmoid(z) - y) / n + lam w,    dJ/db = mean(sigmoid(z) - y)

Learning rate: fixed for the whole run. By default it is 1 / L with
L = lambda_max(X^T X) / (4n) + lam, the Lipschitz constant of the gradient, which
guarantees the loss decreases at every step (the step size is computed once from
the training matrix, before training, and does not change).
Stopping rule: stop when the gradient norm falls below tol, or after max_epochs.
"""
from __future__ import annotations

import numpy as np

from credit_assistant.pipeline import Pipeline


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))        # numerically stable form


class LogisticRegression:
    def __init__(self, lam: float = 0.0, lr: float | None = None, max_epochs: int = 20000, tol: float = 1e-6):
        self.lam, self.lr, self.max_epochs, self.tol = float(lam), lr, int(max_epochs), float(tol)

    def loss(self, X, y, w=None, b=None) -> float:
        w = self.w_ if w is None else w
        b = self.b_ if b is None else b
        z = X @ w + b
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * self.lam * w @ w)

    def gradient(self, X, y, w, b):
        r = sigmoid(X @ w + b) - y
        return X.T @ r / len(y) + self.lam * w, float(r.mean())

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        L = np.linalg.eigvalsh(Xb.T @ Xb).max() / (4 * n) + self.lam
        self.lr_ = float(self.lr if self.lr is not None else 1.0 / L)
        w, b = np.zeros(d), 0.0                       # convex problem: zero start, no randomness needed
        hist = [self.loss(X, y, w, b)]
        self.converged_ = False
        for epoch in range(self.max_epochs):          # epoch loop
            gw, gb = self.gradient(X, y, w, b)
            if np.sqrt(gw @ gw + gb * gb) < self.tol:
                self.converged_ = True
                break
            w = w - self.lr_ * gw
            b = b - self.lr_ * gb
            hist.append(self.loss(X, y, w, b))
        self.w_, self.b_ = w, b
        self.loss_history_ = np.asarray(hist)
        self.epochs_ = len(hist) - 1
        return self

    def logit(self, X):
        return np.asarray(X, dtype=np.float64) @ self.w_ + self.b_

    def predict_proba(self, X):
        return sigmoid(self.logit(X))


class LogisticScorer:
    """Pipeline + logistic regression: raw attribute columns -> risk logit. Additive per attribute."""

    name = "logistic_regression"
    additive = True

    def __init__(self, pipeline: Pipeline, model: LogisticRegression):
        self.pipeline, self.model = pipeline, model

    def logit_cols(self, cols):
        return self.model.logit(self.pipeline.transform_cols(cols))

    def proba_cols(self, cols):
        return sigmoid(self.logit_cols(cols))

    def attribute_term(self, attr, values):
        """Contribution of one attribute to the logit (bias excluded) for an array of raw values."""
        if attr not in self.pipeline.attributes:
            return np.zeros(len(np.atleast_1d(values)))
        return self.pipeline.attribute_features(attr, values) @ self.model.w_[self.pipeline.feature_index_[attr]]


def fit_logistic(train_df, y_train, exclude=(), lam=0.0, **kw) -> LogisticScorer:
    pipe = Pipeline(exclude=exclude).fit(train_df)
    model = LogisticRegression(lam=lam, **kw).fit(pipe.transform(train_df), y_train)
    return LogisticScorer(pipe, model)
