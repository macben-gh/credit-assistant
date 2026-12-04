"""Leak-free preprocessing: one-hot encoding and standardisation (Weeks 1 and 4).

Pipeline.fit sees training rows only. It learns, per categorical attribute, the
categories observed in training (sorted) and, per numerical attribute, the
training mean and population standard deviation. transform applies those fitted
values to any rows. A category not seen in training (or not in the code-book)
encodes as an all-zero block, so it can never raise or shift other columns; the
agent's own input validation decides separately whether to abstain.

The same fitted object is used by every model and by the counterfactual search.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from credit_assistant.data import CATEGORICAL, NUMERICAL


class Pipeline:
    def __init__(self, exclude: tuple[str, ...] = ()):
        """exclude: attributes not used as model inputs (e.g. config.PROTECTED_ATTRIBUTES)."""
        self.exclude = tuple(exclude)
        self.numerical = [c for c in NUMERICAL if c not in self.exclude]
        self.categorical = [c for c in CATEGORICAL if c not in self.exclude]
        self.fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "Pipeline":
        xn = train[self.numerical].to_numpy(dtype=np.float64)
        self.mean_ = xn.mean(axis=0)
        sd = xn.std(axis=0)                       # population SD (ddof = 0)
        self.scale_ = np.where(sd > 0, sd, 1.0)   # guard constant columns
        self.categories_ = {c: sorted(pd.unique(train[c]).tolist()) for c in self.categorical}
        k_max = max(len(v) for v in self.categories_.values()) if self.categorical else 0
        # padded (n_cat, k_max) table of categories; '' marks padding
        self._cat_table = np.array([v + [""] * (k_max - len(v)) for v in self.categories_.values()],
                                   dtype="<U8").reshape(len(self.categorical), k_max)
        self._cat_valid = self._cat_table != ""
        self.feature_names_ = list(self.numerical) + [f"{c}={k}" for c in self.categorical
                                                      for k in self.categories_[c]]
        self.n_train_ = len(train)
        self.fitted = True
        return self

    # ------------------------------------------------------------------ transform (vectorised)
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Pipeline must be fitted on training data first")
        xn = (df[self.numerical].to_numpy(dtype=np.float64) - self.mean_) / self.scale_
        xc = df[self.categorical].to_numpy().astype("<U8")                 # (n, n_cat)
        onehot = (xc[:, :, None] == self._cat_table[None, :, :])           # (n, n_cat, k_max)
        onehot = onehot[:, self._cat_valid].astype(np.float64)            # (n, n_onehot)
        return np.hstack([xn, onehot])

    def fit_transform(self, train: pd.DataFrame) -> np.ndarray:
        return self.fit(train).transform(train)

    # ------------------------------------------------------------------ loop version (Week 1 timing only)
    def transform_loop(self, df: pd.DataFrame) -> np.ndarray:
        """Deliberate pure-Python reference used only for the loop-versus-vector timing."""
        if not self.fitted:
            raise RuntimeError("Pipeline must be fitted on training data first")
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
