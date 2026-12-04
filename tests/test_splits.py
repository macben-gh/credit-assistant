import numpy as np

import config
from credit_assistant import data


def _y():
    return data.load_dataset().y.to_numpy()


def test_sizes_disjoint_and_complete():
    s = data.make_splits(_y(), config.SEED)
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (600, 200, 200)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert len(set(all_idx.tolist())) == 1000


def test_stratified_by_target():
    y = _y()
    s = data.make_splits(y, config.SEED)
    for part in s.values():
        assert abs(y[part].mean() - 0.3) < 1e-9


def test_reproducible_and_seed_dependent():
    y = _y()
    assert data.make_splits(y, 42) == data.make_splits(y, 42)
    assert data.make_splits(y, 42)["test"] != data.make_splits(y, 43)["test"]


def test_saved_splits_match(tmp_path):
    y = _y()
    p = tmp_path / "splits.json"
    data.save_splits(y, path=p)
    loaded = data.load_splits(config.SEED, path=p)
    assert loaded["test"].tolist() == data.make_splits(y, config.SEED)["test"]
