import numpy as np
import pytest

import config
from credit_assistant import data
from credit_assistant.pipeline import Pipeline


@pytest.fixture(scope="module")
def setup():
    df = data.load_dataset()
    s = data.load_splits(config.SEED)
    return df, s, Pipeline().fit(df.iloc[s["train"]])


def test_loop_equals_vectorised(setup):
    df, _, p = setup
    assert np.allclose(p.transform_loop(df), p.transform(df))


def test_fitted_statistics_come_from_training_rows_only(setup):
    df, s, p = setup
    tr = df.iloc[s["train"]]
    assert np.allclose(p.mean_, tr[data.NUMERICAL].mean().to_numpy())
    assert np.allclose(p.scale_, tr[data.NUMERICAL].std(ddof=0).to_numpy())
    assert not np.allclose(p.mean_, df[data.NUMERICAL].mean().to_numpy())
    for c in data.CATEGORICAL:
        assert p.categories_[c] == sorted(set(tr[c]))


def test_training_columns_standardised(setup):
    df, s, p = setup
    X = p.transform(df.iloc[s["train"]])
    k = len(data.NUMERICAL)
    assert np.allclose(X[:, :k].mean(0), 0, atol=1e-12)
    assert np.allclose(X[:, :k].std(0), 1)
    assert np.all(X[:, k:].sum(1) == len(data.CATEGORICAL))   # one active category per attribute


def test_unknown_category_encodes_as_zero_block(setup):
    df, _, p = setup
    row = df.iloc[[0]].copy()
    row["purpose"] = "A47"   # in code-book, never observed in the data
    x = p.transform(row)[0]
    cols = [i for i, n in enumerate(p.feature_names_) if n.startswith("purpose=")]
    assert x[cols].sum() == 0
    assert np.allclose(np.delete(x, cols), np.delete(p.transform(df.iloc[[0]])[0], cols))


def test_exclude_protected_inputs(setup):
    df, s, _ = setup
    p = Pipeline(exclude=config.PROTECTED_ATTRIBUTES).fit(df.iloc[s["train"]])
    names = p.feature_names_
    assert "age" not in names
    assert not any(n.startswith(("personal_status_sex=", "foreign_worker=")) for n in names)


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        Pipeline().transform(data.load_dataset())


def test_bin_edges_and_ranges_from_training_only(setup):
    df, s, p = setup
    tr = df.iloc[s["train"]]
    q = np.linspace(0, 1, p.n_bins + 1)[1:-1]
    for c in p.numerical:
        assert np.array_equal(p.bin_edges_[c], np.unique(np.quantile(tr[c].to_numpy(float), q)))
    assert np.array_equal(p.train_max_, tr[data.NUMERICAL].max().to_numpy())


def test_fit_ignores_rows_outside_training(setup):
    df, s, p = setup
    tampered = df.copy()
    rest = np.concatenate([s["val"], s["test"]])
    tampered.loc[tampered.index[rest], "credit_amount"] = 10**6
    tampered.loc[tampered.index[rest], "purpose"] = "A47"
    q = Pipeline().fit(tampered.iloc[s["train"]])
    assert np.allclose(q.mean_, p.mean_) and q.categories_ == p.categories_


def test_discretise_codes(setup):
    df, _, p = setup
    d = p.discretise(df)
    assert d.shape == (len(df), 20)
    assert np.all(d < p.n_levels_[None, :])                       # every value known
    row = df.iloc[[0]].copy(); row["savings"] = "A99"
    j = p.attributes.index("savings")
    assert p.discretise(row)[0, j] == p.sentinel_
