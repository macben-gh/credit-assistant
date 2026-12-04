import numpy as np

import config
from credit_assistant import metrics


def test_confusion_matrix_layout():
    # rows actual (good, bad), cols predicted (good, bad)
    cm = metrics.confusion_matrix([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    assert cm.tolist() == [[1, 1], [1, 2]]


def test_expected_cost_hand_case():
    # 1 FP (cost 1) + 1 FN (cost 5) over 5 applicants = 6 / 5
    assert metrics.expected_cost([0, 0, 1, 1, 1], [0, 1, 0, 1, 1]) == 6 / 5


def test_cost_matrix_and_threshold():
    assert config.COST_FN == 5 and config.COST_FP == 1
    assert np.isclose(metrics.bayes_threshold(), 1 / 6)
    assert np.isclose(config.THEORETICAL_THRESHOLD, 1 / 6)
    # at p = 1/6 approving (5p) and rejecting (1 - p) cost the same
    p = 1 / 6
    assert np.isclose(5 * p, 1 - p)


def test_auc_hand_cases():
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert metrics.auc([0, 1], [0.5, 0.5]) == 0.5                     # tie counts one half
    # pairs (pos, neg): (0.4 vs 0.1) win, (0.4 vs 0.6) loss, (0.7 vs 0.1) win, (0.7 vs 0.6) win -> 3/4
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.7]) == 0.75


def test_auc_matches_sklearn_reference():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(config.SEED)
    y = rng.integers(0, 2, 300); s = np.round(rng.random(300), 2)   # rounding creates ties
    assert np.isclose(metrics.auc(y, s), roc_auc_score(y, s))


def test_threshold_sweep_matches_direct_computation():
    rng = np.random.default_rng(config.SEED)
    y = rng.integers(0, 2, 100); p = rng.random(100)
    costs = metrics.threshold_sweep(y, p)
    for t, c in zip(metrics.THRESHOLD_GRID, costs):
        assert np.isclose(c, metrics.expected_cost(y, metrics.predict_reject(p, t)))
    t_best, c_best = metrics.best_threshold(y, p)
    assert c_best == costs.min()
