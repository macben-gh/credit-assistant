"""Leakage test for model selection: the test rows must not influence anything."""
import numpy as np

import config
from credit_assistant import data, experiments


def test_selection_ignores_test_rows(monkeypatch):
    monkeypatch.setitem(experiments.GRIDS, "logistic_regression", [{"lam": 0.1}])
    monkeypatch.setitem(experiments.GRIDS, "mlp", [{"n_hidden": 4, "lam": 0.0}])
    monkeypatch.setitem(experiments.GRIDS, "perceptron", [{"pocket": True, "max_epochs": 20}])
    df = data.load_dataset(); s = data.load_splits(config.SEED)
    scrambled = df.copy()
    rng = np.random.default_rng(config.SEED)
    scrambled.loc[scrambled.index[s["test"]], "y"] = rng.integers(0, 2, len(s["test"]))
    scrambled.loc[scrambled.index[s["test"]], "credit_amount"] = 99_999
    a, _ = experiments.select(df, s)
    b, _ = experiments.select(scrambled, s)
    assert a["_selected"] == b["_selected"]
    for fam in experiments.GRIDS:
        assert a[fam]["threshold"] == b[fam]["threshold"]
        assert np.array_equal(a[fam]["val_scores"], b[fam]["val_scores"])
