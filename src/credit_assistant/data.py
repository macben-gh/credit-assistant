"""Data loading, code-book, validation, splitting and the DIKW mapping (Week 1).

The raw file is the symbolic UCI file german.data (codes such as A11, A34).
It is downloaded once, stored in data/raw/, and from then on loaded only from
the local copy after its SHA-256 hash has been verified, so the project works
offline.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config

# --------------------------------------------------------------------------- schema
# (column name, attribute number, kind, description). Order = column order in german.data.
ATTRIBUTES = [
    ("checking_status", 1, "categorical", "Status of existing checking account"),
    ("duration", 2, "numerical", "Duration in months"),
    ("credit_history", 3, "categorical", "Credit history"),
    ("purpose", 4, "categorical", "Purpose"),
    ("credit_amount", 5, "numerical", "Credit amount (DM)"),
    ("savings", 6, "categorical", "Savings account/bonds"),
    ("employment", 7, "categorical", "Present employment since"),
    ("installment_rate", 8, "numerical", "Installment rate in percentage of disposable income"),
    ("personal_status_sex", 9, "categorical", "Personal status and sex"),
    ("other_debtors", 10, "categorical", "Other debtors / guarantors"),
    ("residence_since", 11, "numerical", "Present residence since (years)"),
    ("property", 12, "categorical", "Property"),
    ("age", 13, "numerical", "Age in years"),
    ("other_installment_plans", 14, "categorical", "Other installment plans"),
    ("housing", 15, "categorical", "Housing"),
    ("existing_credits", 16, "numerical", "Number of existing credits at this bank"),
    ("job", 17, "categorical", "Job"),
    ("num_dependents", 18, "numerical", "Number of people liable to provide maintenance for"),
    ("telephone", 19, "categorical", "Telephone"),
    ("foreign_worker", 20, "categorical", "Foreign worker"),
]
FEATURES = [a[0] for a in ATTRIBUTES]
CATEGORICAL = [a[0] for a in ATTRIBUTES if a[2] == "categorical"]
NUMERICAL = [a[0] for a in ATTRIBUTES if a[2] == "numerical"]
TARGET_RAW = "class_raw"   # 1 = good, 2 = bad (as in the file)
TARGET = "y"               # 1 = bad (default), 0 = good

# Code-book transcribed from german.doc (UCI). Labels are lightly normalised for readability.
CODEBOOK: dict[str, dict[str, str]] = {
    "checking_status": {
        "A11": "< 0 DM", "A12": "0 to < 200 DM",
        "A13": ">= 200 DM or salary assignment for at least 1 year",
        "A14": "no checking account"},
    "credit_history": {
        "A30": "no credits taken / all credits paid back duly",
        "A31": "all credits at this bank paid back duly",
        "A32": "existing credits paid back duly till now",
        "A33": "delay in paying off in the past",
        "A34": "critical account / other credits existing (not at this bank)"},
    "purpose": {
        "A40": "car (new)", "A41": "car (used)", "A42": "furniture/equipment",
        "A43": "radio/television", "A44": "domestic appliances", "A45": "repairs",
        "A46": "education", "A47": "vacation (does not occur)", "A48": "retraining",
        "A49": "business", "A410": "others"},
    "savings": {
        "A61": "< 100 DM", "A62": "100 to < 500 DM", "A63": "500 to < 1000 DM",
        "A64": ">= 1000 DM", "A65": "unknown / no savings account"},
    "employment": {
        "A71": "unemployed", "A72": "< 1 year", "A73": "1 to < 4 years",
        "A74": "4 to < 7 years", "A75": ">= 7 years"},
    "personal_status_sex": {
        "A91": "male: divorced/separated",
        "A92": "female: divorced/separated/married",
        "A93": "male: single", "A94": "male: married/widowed",
        "A95": "female: single (does not occur)"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {
        "A121": "real estate",
        "A122": "building society savings agreement / life insurance",
        "A123": "car or other (not savings)", "A124": "unknown / no property"},
    "other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {
        "A171": "unemployed / unskilled, non-resident", "A172": "unskilled, resident",
        "A173": "skilled employee / official",
        "A174": "management / self-employed / highly qualified / officer"},
    "telephone": {"A191": "none", "A192": "yes, registered under the customer's name"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}
SEX_FROM_STATUS = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}


class DataIntegrityError(RuntimeError):
    """Raised when the local raw file is missing or its hash does not match."""


# --------------------------------------------------------------------------- download / verify
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(force: bool = False) -> None:
    """Download german.data and german.doc from UCI once and store them in data/raw/."""
    if config.RAW_FILE.exists() and config.RAW_DOC_FILE.exists() and not force:
        return
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(config.UCI_ZIP_URL, timeout=60) as r:
        payload = r.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for name, dest in (("german.data", config.RAW_FILE), ("german.doc", config.RAW_DOC_FILE)):
            dest.write_bytes(z.read(name))
    write_checksums()


def write_checksums() -> None:
    lines = [f"{sha256_of(p)}  {p.name}" for p in (config.RAW_FILE, config.RAW_DOC_FILE)]
    (config.DATA_RAW / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def verify_raw(path: Path | None = None, expected: str | None = None) -> str:
    path = Path(path or config.RAW_FILE)
    expected = expected or config.RAW_SHA256
    if not path.exists():
        raise DataIntegrityError(f"{path} not found; run download_raw() once with network access.")
    digest = sha256_of(path)
    if digest != expected:
        raise DataIntegrityError(f"SHA-256 mismatch for {path}: {digest} != {expected}")
    return digest


# --------------------------------------------------------------------------- load / validate
def load_raw(path: Path | None = None, expected_sha256: str | None = None) -> pd.DataFrame:
    """Data level of DIKW: the coded records exactly as stored, after a hash check."""
    path = Path(path or config.RAW_FILE)
    verify_raw(path, expected_sha256)
    df = pd.read_csv(path, sep=" ", header=None, names=FEATURES + [TARGET_RAW], dtype=str)
    for c in NUMERICAL + [TARGET_RAW]:
        df[c] = df[c].astype(np.int64)
    return df


def validate(df: pd.DataFrame) -> None:
    """Schema validation: every code is in the code-book, numerics are positive integers."""
    if df[FEATURES].isna().any().any():
        raise ValueError("missing values found")
    for c in CATEGORICAL:
        bad = set(df[c]) - set(CODEBOOK[c])
        if bad:
            raise ValueError(f"{c}: codes not in code-book: {sorted(bad)}")
    num = df[NUMERICAL].to_numpy()
    if not np.issubdtype(num.dtype, np.integer) or (num < 0).any():
        raise ValueError("numerical attributes must be non-negative integers")
    if TARGET_RAW in df and not set(df[TARGET_RAW]).issubset({1, 2}):
        raise ValueError("target must be 1 (good) or 2 (bad)")


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add y (1 = bad), sex, age_group and a foreign-worker flag; keeps original columns."""
    out = df.copy()
    if TARGET_RAW in out:
        out[TARGET] = (out[TARGET_RAW] == 2).astype(np.int64)
    out["sex"] = out["personal_status_sex"].map(SEX_FROM_STATUS)
    out["age_group"] = np.where(out["age"] < config.AGE_GROUP_CUTOFF,
                                f"under_{config.AGE_GROUP_CUTOFF}", f"{config.AGE_GROUP_CUTOFF}_plus")
    out["is_foreign_worker"] = (out["foreign_worker"] == "A201").astype(np.int64)
    return out


def load_dataset() -> pd.DataFrame:
    """Verified, validated records with derived columns (Information level, coded form)."""
    df = load_raw()
    validate(df)
    return add_derived(df)


def decode(df: pd.DataFrame) -> pd.DataFrame:
    """Replace every categorical code by its readable label (Information level)."""
    out = df.copy()
    for c in CATEGORICAL:
        out[c] = out[c].map(CODEBOOK[c])
    return out


def codebook_table() -> pd.DataFrame:
    rows = []
    for name, num, kind, desc in ATTRIBUTES:
        if kind == "categorical":
            for code, label in CODEBOOK[name].items():
                rows.append((num, name, desc, kind, code, label))
        else:
            rows.append((num, name, desc, kind, "", "integer"))
    return pd.DataFrame(rows, columns=["attribute", "column", "description", "kind", "code", "label"])


# --------------------------------------------------------------------------- splitting
def make_splits(y: np.ndarray, seed: int = config.SEED) -> dict[str, list[int]]:
    """Stratified 60/20/20 train/validation/test split of row indices.

    scikit-learn's train_test_split is used (allowed for splitting); it takes an
    integer random_state, so the configured seed is passed to it directly.
    Stage 1 separates the 60% training set; stage 2 halves the remaining 40%.
    """
    idx = np.arange(len(y))
    holdout = config.VAL_FRAC + config.TEST_FRAC
    tr, rest = train_test_split(idx, test_size=holdout, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=config.TEST_FRAC / holdout,
                              stratify=y[rest], random_state=seed)
    return {"train": sorted(tr.tolist()), "val": sorted(va.tolist()), "test": sorted(te.tolist())}


def save_splits(y: np.ndarray, seeds=config.SEEDS, path: Path = config.SPLITS_FILE) -> dict:
    payload = {"canonical_seed": config.SEED, "fractions": [config.TRAIN_FRAC, config.VAL_FRAC, config.TEST_FRAC],
               "splits": {str(s): make_splits(y, s) for s in seeds}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))
    return payload


def load_splits(seed: int = config.SEED, path: Path = config.SPLITS_FILE) -> dict[str, np.ndarray]:
    payload = json.loads(Path(path).read_text())
    return {k: np.asarray(v, dtype=np.int64) for k, v in payload["splits"][str(seed)].items()}


# --------------------------------------------------------------------------- DIKW
def raw_line(index: int, path: Path | None = None) -> str:
    lines = Path(path or config.RAW_FILE).read_text().splitlines()
    return lines[index]


def information_summary(record: pd.Series) -> str:
    """Plain-language rendering of one decoded record."""
    d = record
    return (f"Checking account: {CODEBOOK['checking_status'][d.checking_status]}; "
            f"{d.duration}-month loan of {d.credit_amount:,} DM for {CODEBOOK['purpose'][d.purpose]}; "
            f"credit history: {CODEBOOK['credit_history'][d.credit_history]}; "
            f"savings: {CODEBOOK['savings'][d.savings]}; employed {CODEBOOK['employment'][d.employment]}; "
            f"installment-rate category {d.installment_rate} (scale 1 to 4); age {d.age} "
            f"({CODEBOOK['personal_status_sex'][d.personal_status_sex]}); "
            f"housing: {CODEBOOK['housing'][d.housing]}; foreign worker: {CODEBOOK['foreign_worker'][d.foreign_worker]}.")


def dikw_table(df: pd.DataFrame, index: int = 0, knowledge_example: str | None = None,
               wisdom_example: str | None = None) -> pd.DataFrame:
    """DIKW mapping with one concrete record traced through all four levels.

    The Knowledge and Wisdom examples need the rule base, models and agent; until
    those exist (Phases 2 to 4) the cells say so instead of inventing values.
    """
    rec = df.iloc[index]
    pending = "Pending: produced by the agent once rules and models are fitted (Phase 4)."
    rows = [
        ("Data", "Raw coded records as stored in german.data",
         "data/raw/german.data (SHA-256 verified)", f"Row {index}: \"{raw_line(index)}\""),
        ("Information", "Decoded, typed and schema-validated features",
         "data.load_dataset(), data.decode(), code-book", information_summary(rec)),
        ("Knowledge", "Lending-policy rules and learned model parameters",
         "rules.py rule base; Naive Bayes likelihoods; regression, perceptron and MLP weights",
         knowledge_example or pending),
        ("Wisdom", "Cost-sensitive decision, counterfactual explanation, routing of rejections to a human",
         "agent.screen(): threshold from the 5:1 cost matrix, A* counterfactual, REFER-TO-HUMAN",
         wisdom_example or pending),
    ]
    return pd.DataFrame(rows, columns=["level", "definition", "project_artefact", "example_record"])
