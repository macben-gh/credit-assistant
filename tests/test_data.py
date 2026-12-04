import numpy as np
import pytest

import config
from credit_assistant import data


@pytest.fixture(scope="module")
def df():
    return data.load_dataset()


def test_hash_matches_recorded_value():
    assert data.verify_raw() == config.RAW_SHA256
    assert data.sha256_of(config.RAW_DOC_FILE) == config.RAW_DOC_SHA256


def test_tampered_file_is_rejected(tmp_path):
    bad = tmp_path / "german.data"
    bad.write_text(config.RAW_FILE.read_text().replace("A11", "A12", 1))
    with pytest.raises(data.DataIntegrityError):
        data.load_raw(bad)


def test_shape_classes_and_missing(df):
    assert len(df) == 1000
    assert len(data.FEATURES) == 20 and len(data.NUMERICAL) == 7 and len(data.CATEGORICAL) == 13
    assert df[data.FEATURES].isna().sum().sum() == 0
    assert (df.y == 0).sum() == 700 and (df.y == 1).sum() == 300


def test_target_encoding_bad_is_one(df):
    assert np.array_equal(df.y.to_numpy(), (df.class_raw == 2).astype(int).to_numpy())


def test_every_code_is_in_codebook(df):
    for c in data.CATEGORICAL:
        assert set(df[c]) <= set(data.CODEBOOK[c])


def test_codebook_covers_doc_codes():
    doc = config.RAW_DOC_FILE.read_text()
    for c, codes in data.CODEBOOK.items():
        for code in codes:
            assert f"{code} " in doc or f"{code}:" in doc, code


def test_first_record_matches_raw_line(df):
    r = df.iloc[0]
    assert data.raw_line(0).split()[:5] == ["A11", "6", "A34", "A43", "1169"]
    assert (r.checking_status, r.duration, r.credit_amount, r.age) == ("A11", 6, 1169, 67)


def test_a95_absent_and_sex_derivation(df):
    assert "A95" not in set(df.personal_status_sex)
    assert set(df.loc[df.personal_status_sex == "A92", "sex"]) == {"female"}
    assert set(df.loc[df.personal_status_sex.isin(["A91", "A93", "A94"]), "sex"]) == {"male"}


def test_age_group_boundary():
    import pandas as pd
    raw = data.load_raw().iloc[:3].copy()
    raw["age"] = [24, 25, 26]
    out = data.add_derived(raw)
    assert out.age_group.tolist() == ["under_25", "25_plus", "25_plus"]


def test_validation_rejects_unknown_code():
    raw = data.load_raw().iloc[:2].copy()
    raw.loc[raw.index[0], "savings"] = "A69"
    with pytest.raises(ValueError):
        data.validate(raw)


def test_decode_gives_labels(df):
    dec = data.decode(df.iloc[[0]])
    assert dec.checking_status.iloc[0] == "< 0 DM"
    assert dec.credit_history.iloc[0].startswith("critical account")
