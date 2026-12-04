import numpy as np
import pytest
from sklearn.naive_bayes import CategoricalNB   # reference comparison only

import config
from credit_assistant import data
from credit_assistant.naive_bayes import NaiveBayes, fit_naive_bayes


def test_hand_computed_posterior():
    # one feature with 2 levels; class 0: levels [0, 0, 1], class 1: [1]
    X = np.array([[0], [0], [1], [1]]); y = np.array([0, 0, 0, 1])
    nb = NaiveBayes(alpha=1.0).fit(X, y, n_levels=np.array([2]), sentinel=2)
    # P(x=1|0) = (1+1)/(3+2) = 2/5 ; P(x=1|1) = (1+1)/(1+2) = 2/3 ; priors 3/4, 1/4
    num = 0.25 * 2 / 3
    expected = num / (num + 0.75 * 2 / 5)
    assert np.isclose(nb.predict_proba(np.array([[1]]))[0], expected)


def test_sentinel_is_uninformative():
    X = np.array([[0], [1], [1], [0]]); y = np.array([0, 0, 1, 1])
    nb = NaiveBayes().fit(X, y, n_levels=np.array([2]), sentinel=2)
    assert np.isclose(nb.predict_proba(np.array([[2]]))[0], 0.5)   # equals the prior


def test_log_space_no_underflow():
    rng = np.random.default_rng(config.SEED)
    X = rng.integers(0, 2, size=(200, 2000)); y = rng.integers(0, 2, 200)
    p = NaiveBayes().fit(X, y, np.full(2000, 2), 2).predict_proba(X)
    assert np.all(np.isfinite(p))


@pytest.mark.parametrize("n_bins", [3, 5, 8])
def test_matches_sklearn_categoricalnb_reference(n_bins):
    df = data.load_dataset(); s = data.load_splits(config.SEED)
    tr, va = df.iloc[s["train"]], df.iloc[s["val"]]
    sc = fit_naive_bayes(tr, tr.y.to_numpy(), n_bins=n_bins)
    pipe = sc.pipeline
    ref = CategoricalNB(alpha=1.0, min_categories=pipe.n_levels_).fit(pipe.discretise(tr), tr.y)
    ours = sc.model.predict_proba(pipe.discretise(va))
    assert np.abs(ours - ref.predict_proba(pipe.discretise(va))[:, 1]).max() < 1e-10


def test_attribute_terms_sum_to_logit():
    df = data.load_dataset(); s = data.load_splits(config.SEED)
    tr = df.iloc[s["train"]]
    sc = fit_naive_bayes(tr, tr.y.to_numpy())
    row = df.iloc[s["val"]].iloc[:5]
    total = sc.bias + sum(sc.attribute_term(a, row[a].to_numpy()) for a in sc.pipeline.attributes)
    assert np.allclose(total, sc.logit_cols(sc.pipeline.cols(row)))
