"""Week 7: one-hidden-layer MLP with hand-derived backpropagation.

Architecture: input -> hidden (tanh) -> 1 output (sigmoid).
Loss: J = (1/n) sum BCE + (lam/2)(||W1||^2 + ||W2||^2)   (biases not regularised).

Forward:  Z1 = X W1 + b1,  A1 = tanh(Z1),  z2 = A1 W2 + b2,  p = sigmoid(z2)
Backward (derived by hand; dJ/dz2 for sigmoid + BCE is (p - y)/n):
    dz2 = (p - y) / n                      (n, 1)
    dW2 = A1^T dz2 + lam W2,  db2 = sum(dz2)
    dA1 = dz2 W2^T
    dZ1 = dA1 * (1 - A1^2)                  (tanh' = 1 - tanh^2)
    dW1 = X^T dZ1 + lam W1,   db1 = sum(dZ1, axis 0)

Initialisation: Xavier/Glorot uniform, U(-a, a) with a = sqrt(6 / (fan_in + fan_out)),
from np.random.default_rng(seed). Training: mini-batch Adam (hand-written), seeded
shuffling each epoch, early stopping on validation loss (patience), best weights restored.
"""
from __future__ import annotations

import numpy as np

from credit_assistant.logistic import sigmoid
from credit_assistant.pipeline import Pipeline

PARAMS = ("W1", "b1", "W2", "b2")


def init_params(n_in: int, n_hidden: int, rng) -> dict:
    a1 = np.sqrt(6.0 / (n_in + n_hidden))
    a2 = np.sqrt(6.0 / (n_hidden + 1))
    return {"W1": rng.uniform(-a1, a1, (n_in, n_hidden)), "b1": np.zeros(n_hidden),
            "W2": rng.uniform(-a2, a2, (n_hidden, 1)), "b2": np.zeros(1)}


def forward(params, X):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = np.tanh(Z1)
    z2 = (A1 @ params["W2"] + params["b2"])[:, 0]
    return z2, A1


def loss(params, X, y, lam) -> float:
    z2, _ = forward(params, X)
    bce = np.mean(np.logaddexp(0.0, z2) - y * z2)
    return float(bce + 0.5 * lam * (np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2)))


def gradients(params, X, y, lam) -> dict:
    n = len(y)
    z2, A1 = forward(params, X)
    dz2 = ((sigmoid(z2) - y) / n)[:, None]
    dW2 = A1.T @ dz2 + lam * params["W2"]
    db2 = dz2.sum(axis=0)
    dZ1 = (dz2 @ params["W2"].T) * (1.0 - A1 ** 2)
    dW1 = X.T @ dZ1 + lam * params["W1"]
    db1 = dZ1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


class MLP:
    def __init__(self, n_hidden=8, lam=0.0, lr=1e-3, batch_size=32, max_epochs=500, patience=30,
                 seed=42, beta1=0.9, beta2=0.999, eps=1e-8):
        self.n_hidden, self.lam, self.lr = int(n_hidden), float(lam), float(lr)
        self.batch_size, self.max_epochs, self.patience = int(batch_size), int(max_epochs), int(patience)
        self.seed, self.beta1, self.beta2, self.eps = int(seed), beta1, beta2, eps

    def fit(self, X, y, X_val, y_val) -> "MLP":
        X = np.asarray(X, np.float64); y = np.asarray(y, np.float64)
        X_val = np.asarray(X_val, np.float64); y_val = np.asarray(y_val, np.float64)
        rng = np.random.default_rng(self.seed)
        P = init_params(X.shape[1], self.n_hidden, rng)
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v = {k: np.zeros_like(val) for k, val in P.items()}
        t = 0
        best_val, best_P, best_epoch, wait = np.inf, {k: a.copy() for k, a in P.items()}, 0, 0
        tr_hist, va_hist = [], []
        for epoch in range(self.max_epochs):                   # epoch loop
            order = rng.permutation(len(y))
            for start in range(0, len(y), self.batch_size):    # mini-batches within the epoch
                idx = order[start:start + self.batch_size]
                g = gradients(P, X[idx], y[idx], self.lam)
                t += 1
                for k in PARAMS:                               # Adam update per tensor (4 tensors)
                    m[k] = self.beta1 * m[k] + (1 - self.beta1) * g[k]
                    v[k] = self.beta2 * v[k] + (1 - self.beta2) * g[k] ** 2
                    mh = m[k] / (1 - self.beta1 ** t)
                    vh = v[k] / (1 - self.beta2 ** t)
                    P[k] = P[k] - self.lr * mh / (np.sqrt(vh) + self.eps)
            tr_hist.append(loss(P, X, y, self.lam))
            va = loss(P, X_val, y_val, 0.0)                    # early stopping on validation BCE
            va_hist.append(va)
            if va < best_val - 1e-6:
                best_val, best_P, best_epoch, wait = va, {k: a.copy() for k, a in P.items()}, epoch + 1, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.params_ = best_P
        self.best_epoch_, self.epochs_run_ = best_epoch, len(tr_hist)
        self.train_loss_history_, self.val_loss_history_ = np.asarray(tr_hist), np.asarray(va_hist)
        return self

    def logit(self, X):
        return forward(self.params_, np.asarray(X, np.float64))[0]

    def predict_proba(self, X):
        return sigmoid(self.logit(X))


class MLPScorer:
    name = "mlp"
    additive = False

    def __init__(self, pipeline: Pipeline, model: MLP):
        self.pipeline, self.model = pipeline, model

    def logit_cols(self, cols):
        return self.model.logit(self.pipeline.transform_cols(cols))

    def proba_cols(self, cols):
        return sigmoid(self.logit_cols(cols))


def fit_mlp(train_df, y_train, val_df, y_val, exclude=(), **kw) -> MLPScorer:
    pipe = Pipeline(exclude=exclude).fit(train_df)
    model = MLP(**kw).fit(pipe.transform(train_df), y_train, pipe.transform(val_df), y_val)
    return MLPScorer(pipe, model)
