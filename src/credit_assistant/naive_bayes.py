"""Week 4: Naive Bayes estimate of P(bad | x), from first principles in log space.

Every attribute is treated as categorical: the 13 categorical attributes by their
code-book position, the 7 numerical attributes by training-quantile bin (both from
Pipeline.discretise). Likelihoods use Laplace (add-alpha) smoothing:

    P(x_f = k | c) = (count(c, f, k) + alpha) / (N_c + alpha * K_f)

and the posterior is computed from log prior + sum of log likelihoods. A value
outside the code-book (sentinel index) contributes nothing to either class.

Because the log-odds is a sum of one term per attribute, the model also exposes
attribute_term(), which the A* heuristic uses to bound the largest logit reduction
any single counterfactual action can achieve.
"""
from __future__ import annotations

import numpy as np

from credit_assistant.pipeline import Pipeline


class NaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)

    def fit(self, Xd: np.ndarray, y: np.ndarray, n_levels: np.ndarray, sentinel: int) -> "NaiveBayes":
        Xd = np.asarray(Xd, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)
        K = np.asarray(n_levels, dtype=np.int64)
        width = int(sentinel) + 1
        Y = np.stack([y == 0, y == 1], axis=1).astype(np.float64)                 # (n, 2)
        onehot = (Xd[:, :, None] == np.arange(width)[None, None, :]).astype(np.float64)  # (n, F, W)
        counts = np.einsum("nc,nfk->cfk", Y, onehot)                              # (2, F, W)
        n_c = Y.sum(axis=0)                                                       # (2,)
        valid = np.arange(width)[None, :] < K[:, None]                            # (F, W)
        with np.errstate(divide="ignore"):
            loglik = np.log(counts + self.alpha) - np.log(n_c[:, None, None] + self.alpha * K[None, :, None])
        self.log_lik_ = np.where(valid[None], loglik, 0.0)                         # sentinel / padding -> 0
        self.log_prior_ = np.log(n_c / n_c.sum())
        self.counts_ = counts
        self.n_levels_ = K
        return self

    def joint_log(self, Xd: np.ndarray) -> np.ndarray:
        """log P(c) + sum_f log P(x_f | c), shape (n, 2)."""
        Xd = np.asarray(Xd, dtype=np.int64)
        f = np.arange(Xd.shape[1])[None, :]
        ll = self.log_lik_[:, f, Xd]                                               # (2, n, F)
        return self.log_prior_[None, :] + ll.sum(axis=2).T

    def logit(self, Xd: np.ndarray) -> np.ndarray:
        j = self.joint_log(Xd)
        return j[:, 1] - j[:, 0]

    def predict_proba(self, Xd: np.ndarray) -> np.ndarray:
        """P(bad | x), computed stably from the log-odds."""
        z = self.logit(Xd)
        return 1.0 / (1.0 + np.exp(-z))


class NaiveBayesScorer:
    """Pipeline + Naive Bayes: maps raw attribute columns to the risk logit."""

    name = "naive_bayes"
    additive = True

    def __init__(self, pipeline: Pipeline, model: NaiveBayes):
        self.pipeline, self.model = pipeline, model
        self._term = model.log_lik_[1] - model.log_lik_[0]                         # (F, W)
        self._index = {a: i for i, a in enumerate(pipeline.attributes)}
        self.bias = float(model.log_prior_[1] - model.log_prior_[0])

    def logit_cols(self, cols: dict) -> np.ndarray:
        return self.model.logit(self.pipeline.discretise_cols(cols))

    def proba_cols(self, cols: dict) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit_cols(cols)))

    def attribute_term(self, attr: str, values) -> np.ndarray:
        """Contribution of one attribute to the logit, for an array of raw values."""
        if attr not in self._index:
            return np.zeros(len(np.atleast_1d(values)))
        values = np.atleast_1d(values)
        cols = {a: np.repeat(np.asarray(["A11" if a in self.pipeline.categorical else 0], dtype=object),
                             len(values)) for a in self.pipeline.attributes}
        cols[attr] = values
        codes = self.pipeline.discretise_cols(cols)[:, self._index[attr]]
        return self._term[self._index[attr], codes]


def fit_naive_bayes(train_df, y_train, exclude=(), n_bins=5, alpha=1.0) -> NaiveBayesScorer:
    pipe = Pipeline(exclude=exclude, n_bins=n_bins).fit(train_df)
    nb = NaiveBayes(alpha).fit(pipe.discretise(train_df), y_train, pipe.n_levels_, pipe.sentinel_)
    return NaiveBayesScorer(pipe, nb)
