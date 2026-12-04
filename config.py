"""Single source of configuration for the Transparent Credit-Screening Assistant.

Every random operation in the project receives SEED (or a seed derived from
SEEDS) and builds its generator with np.random.default_rng(seed).
"""
from pathlib import Path

# ---------------------------------------------------------------- seeds
SEED = 42                      # global seed (canonical split, saved models, demo)
SEEDS = (42, 43, 44, 45, 46)   # repeated-seed headline comparison (Section 4)

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
SPLITS_FILE = DATA_PROCESSED / "splits.json"

# ---------------------------------------------------------------- data source
UCI_DATASET_ID = 144
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data"
DATASET_DOI = "https://doi.org/10.24432/C5NC77"
DATASET_LICENCE = "Creative Commons Attribution 4.0 International (CC BY 4.0)"
LICENCE_CHECKED_ON = "2026-12-04"
RAW_FILE = DATA_RAW / "german.data"
RAW_DOC_FILE = DATA_RAW / "german.doc"
# SHA-256 of the files as downloaded from UCI on LICENCE_CHECKED_ON.
RAW_SHA256 = "b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871"
RAW_DOC_SHA256 = "69b92cb551111bc37098698288849c96f0fd87ce81a2e54451ff39aa1e53fe49"

# ---------------------------------------------------------------- cost matrix
# Rows = actual, columns = predicted; index 0 = good, 1 = bad (y = 1 means bad).
COST_MATRIX = ((0.0, 1.0),     # actual good: predicted good 0, predicted bad (FP) 1
               (5.0, 0.0))     # actual bad:  predicted good (FN) 5, predicted bad 0
COST_FN = COST_MATRIX[1][0]    # approving a bad applicant
COST_FP = COST_MATRIX[0][1]    # rejecting a good applicant
# Bayes-optimal threshold for calibrated P(bad): reject when p > C_FP / (C_FP + C_FN) = 1/6.
THEORETICAL_THRESHOLD = COST_FP / (COST_FP + COST_FN)

# ---------------------------------------------------------------- splits
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20

# ---------------------------------------------------------------- protected / sensitive
PROTECTED_ATTRIBUTES = ("age", "personal_status_sex", "foreign_worker")
AGE_GROUP_CUTOFF = 25          # "under 25" versus "25 and over"

# ---------------------------------------------------------------- evaluation
BOOTSTRAP_RESAMPLES = 1000
TIMING_REPEATS = 7

# ---------------------------------------------------------------- search budgets (Week 3)
SEARCH_COST_CAP = 15
SEARCH_NODE_CAP = 20_000

# ---------------------------------------------------------------- group (report title page, Appendix B, demo script)
MEMBER_A = "ONWUEKWE STEPHEN CHIMANKPA"
MEMBER_B = "OKOH CHARLES CHIBUIKE"
