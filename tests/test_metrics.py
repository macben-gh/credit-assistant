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
