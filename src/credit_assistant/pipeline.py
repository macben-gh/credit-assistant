"""Leak-free preprocessing (Weeks 1 and 4).

Pipeline.fit sees training rows only. It learns:
- per categorical attribute, the categories observed in training (sorted), for one-hot encoding;
- per numerical attribute, the training mean and population standard deviation, for
  standardisation, the training minimum and maximum (used by the input-range guardrail),
  and training-quantile bin edges (used by Naive Bayes).

Two representations are produced from the same fitted object:
- transform / transform_cols: standardised numericals followed by one-hot categoricals
  (used by logistic regression, the perceptron and the MLP);
- discretise / discretise_cols: one integer per attribute, the training-quantile bin
  for numericals and the code-book position for categoricals (used by Naive Bayes).

Unknown values are handled safely: a category not seen in training encodes as an
all-zero one-hot block, and a code outside the code-book discretises to a sentinel
index that Naive Bayes treats as uninformative. The agent's input validation decides
separately whether to abstain.

Records can be passed as a DataFrame or as a dict of column arrays ("cols"); the
counterfactual search uses the dict form so that every goal check re-runs exactly
this fitted pipeline on the modified record without DataFrame overhead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from credit_assistant.data import CATEGORICAL, CODEBOOK, NUMERICAL


def _padded(table: list[list[str]], width: int) -> np.ndarray:
    return np.array([v + [""] * (width - len(v)) for v in table], dtype="<U8").reshape(len(table), width)


def _match_index(values: np.ndarray, table: np.ndarray, valid: np.ndarray, missing: int) -> np.ndarray:
    """Position of each value in its row of `table`; `missing` where absent. values (n, F)."""
    hit = (values[:, :, None] == table[None, :, :]) & valid[None]
    return np.where(hit.any(axis=2), hit.argmax(axis=2), missing)


class Pipeline:
    def __init__(self, exclude: tuple[str, ...] = (), n_bins: int = 5):
        """exclude: attributes not used as model inputs (e.g. config.PROTECTED_ATTRIBUTES).
        n_bins: number of training-quantile bins per numerical attribute (Naive Bayes)."""
        self.exclude = tuple(exclude)
        self.n_bins = int(n_bins)
        self.numerical = [c for c in NUMERICAL if c not in self.exclude]
        self.categorical = [c for c in CATEGORICAL if c not in self.exclude]
        self.attributes = self.numerical + self.categorical
        self.fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "Pipeline":
        xn = train[self.numerical].to_numpy(dtype=np.float64)
        self.mean_ = xn.mean(axis=0)
        sd = xn.std(axis=0)                       # population SD (ddof = 0)
        self.scale_ = np.where(sd > 0, sd, 1.0)   # guard constant columns
        self.train_min_ = xn.min(axis=0)
        self.train_max_ = xn.max(axis=0)
        # one-hot categories: those observed in training
        self.categories_ = {c: sorted(pd.unique(train[c]).tolist()) for c in self.categorical}
        # discretisation: training-quantile bin edges (duplicates removed for tied integers)
        q = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.bin_edges_ = {c: np.unique(np.quantile(xn[:, j], q)) for j, c in enumerate(self.numerical)}
        self.n_train_ = len(train)
        return self._build()

    def _build(self) -> "Pipeline":
        """Derive lookup tables from the learned state (shared by fit and from_state)."""
        k_max = max((len(v) for v in self.categories_.values()), default=0)
        self._cat_table = _padded(list(self.categories_.values()), k_max)
        self._cat_valid = self._cat_table != ""
        self.feature_names_ = list(self.numerical) + [f"{c}={k}" for c in self.categorical
                                                      for k in self.categories_[c]]
        self.feature_index_ = {a: np.array([i for i, n in enumerate(self.feature_names_)
                                            if n == a or n.startswith(a + "=")]) for a in self.attributes}
        cb = [list(CODEBOOK[c]) for c in self.categorical]
        self.n_levels_ = np.array([len(self.bin_edges_[c]) + 1 for c in self.numerical]
                                  + [len(v) for v in cb], dtype=np.int64)
        self.sentinel_ = int(self.n_levels_.max())      # index for out-of-code-book values
        self._cb_table = _padded(cb, max((len(v) for v in cb), default=0))
        self._cb_valid = self._cb_table != ""
        self.fitted = True
        return self

    # ------------------------------------------------------------------ persistence (JSON-safe)
    def get_state(self) -> dict:
        self._check()
        return {"exclude": list(self.exclude), "n_bins": self.n_bins, "n_train": self.n_train_,
                "mean": self.mean_.tolist(), "scale": self.scale_.tolist(),
                "train_min": self.train_min_.tolist(), "train_max": self.train_max_.tolist(),
                "categories": self.categories_, "bin_edges": {k: v.tolist() for k, v in self.bin_edges_.items()}}

    @classmethod
    def from_state(cls, st: dict) -> "Pipeline":
        p = cls(exclude=tuple(st["exclude"]), n_bins=st["n_bins"])
        p.mean_, p.scale_ = np.asarray(st["mean"]), np.asarray(st["scale"])
        p.train_min_, p.train_max_ = np.asarray(st["train_min"]), np.asarray(st["train_max"])
        p.categories_ = {k: list(v) for k, v in st["categories"].items()}
        p.bin_edges_ = {k: np.asarray(v, dtype=np.float64) for k, v in st["bin_edges"].items()}
        p.n_train_ = st["n_train"]
        return p._build()

    def _check(self):
        if not self.fitted:
            raise RuntimeError("Pipeline must be fitted on training data first")

    def cols(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {c: df[c].to_numpy() for c in self.attributes}

    # ------------------------------------------------------------------ one-hot + standardised
    def transform_cols(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        self._check()
        xn = np.column_stack([np.asarray(cols[c], dtype=np.float64) for c in self.numerical])
        xn = (xn - self.mean_) / self.scale_
        xc = np.column_stack([np.asarray(cols[c]).astype("<U8") for c in self.categorical])
        onehot = (xc[:, :, None] == self._cat_table[None, :, :])           # (n, n_cat, k_max)
        onehot = onehot[:, self._cat_valid].astype(np.float64)            # (n, n_onehot)
        return np.hstack([xn, onehot])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.transform_cols(self.cols(df))

    def fit_transform(self, train: pd.DataFrame) -> np.ndarray:
        return self.fit(train).transform(train)

    def attribute_features(self, attr: str, values) -> np.ndarray:
        """The transformed columns of one attribute for an array of raw values, shape (n, k)."""
        self._check()
        v = np.atleast_1d(values)
        if attr in self.numerical:
            j = self.numerical.index(attr)
            return ((v.astype(np.float64) - self.mean_[j]) / self.scale_[j])[:, None]
        cats = np.asarray(self.categories_[attr], dtype="<U8")
        return (v.astype("<U8")[:, None] == cats[None, :]).astype(np.float64)

    # ------------------------------------------------------------------ discrete codes (Naive Bayes)
    def discretise_cols(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        self._check()
        n = len(np.asarray(cols[self.attributes[0]]))
        bins = [np.searchsorted(self.bin_edges_[c], np.asarray(cols[c], dtype=np.float64), side="right")
                for c in self.numerical]
        xn = np.column_stack(bins) if bins else np.empty((n, 0), dtype=np.int64)
        xc = np.column_stack([np.asarray(cols[c]).astype("<U8") for c in self.categorical])
        ci = _match_index(xc, self._cb_table, self._cb_valid, self.sentinel_)
        return np.hstack([xn, ci]).astype(np.int64)

    def discretise(self, df: pd.DataFrame) -> np.ndarray:
        self._check()
        return self.discretise_cols(self.cols(df))

    # ------------------------------------------------------------------ loop version (Week 1 timing only)
    def transform_loop(self, df: pd.DataFrame) -> np.ndarray:
        """Deliberate pure-Python reference used only for the loop-versus-vector timing."""
        self._check()
        num_rows = df[self.numerical].values.tolist()
        cat_rows = df[self.categorical].values.tolist()
        means = self.mean_.tolist()
        scales = self.scale_.tolist()
        cats = [self.categories_[c] for c in self.categorical]
        out = []
        for num, cat in zip(num_rows, cat_rows):
            row = []
            for j in range(len(num)):
                row.append((float(num[j]) - means[j]) / scales[j])
            for j in range(len(cat)):
                for k in cats[j]:
                    row.append(1.0 if cat[j] == k else 0.0)
            out.append(row)
        return np.array(out, dtype=np.float64)
