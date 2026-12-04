# Week 1: DIKW and vectorisation (data.py, timing.py)

**What it does.** Maps the project onto Data (raw codes in german.data), Information (decoded, validated features), Knowledge (rules and model parameters) and Wisdom (the cost-sensitive decision, counterfactual and referral), tracing row 0 through all four. Times two real steps, encoding all 1,000 records and the logistic-regression gradient, as pure Python loops and as NumPy.

**Why it was designed this way.** DIKW shows where each component adds meaning. Two timing steps were used because encoding alone gave only a small speed-up, and the gradient is the step that runs thousands of times in training.

**How it was verified.** np.allclose on both pairs of outputs; timeit with 7 repeats; unit tests in tests/test_timing.py and tests/test_data.py (code-book, hash, DIKW).

**Key result.** Speed-up 159x for the gradient, 2.7x for encoding (results/timing.csv; varies per run).

**Likely examiner questions**

- *Why is encoding so much less accelerated?* It is dominated by string comparisons against category codes, which NumPy cannot vectorise as well as arithmetic.
- *Where are the model weights in DIKW?* Knowledge, alongside the rules: they are general patterns learned from data.
- *What makes a decision Wisdom rather than Knowledge?* It applies knowledge under the cost matrix and the guardrails to a specific case and chooses an action (approve or refer).
