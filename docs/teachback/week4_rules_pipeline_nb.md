# Week 4: Rules, leak-free pipeline and Naive Bayes (rules.py, pipeline.py, naive_bayes.py)

**What it does.** 10 illustrative Horn-clause policy rules forward-chained to a fixed point with a trace; a Pipeline fitted on training rows that one-hot encodes, standardises and bins; categorical Naive Bayes with Laplace smoothing in log space.

**Why it was designed this way.** Rules make policy explicit and auditable; the chain (R1/R2 to R5 to R6) shows inference, not lookup. One fitted pipeline shared by every model and the search guarantees consistency and no leakage.

**How it was verified.** Hand-checked forward-chaining cases, an import-time protected-attribute check, leakage tests on fitted statistics, and a reference comparison with scikit-learn CategoricalNB.

**Key result.** NB matched the reference to 1.6e-15; validation cost 0.455; five-seed test cost 0.565.

**Likely examiner questions**

- *Why did R7 and R8 never fire on test?* Their conjunctions are rare in 200 applicants; they remain valid policy but untested in practice there.
- *How are unseen categories handled?* An all-zero one-hot block, and a sentinel bin that contributes 0 log-likelihood in Naive Bayes; the agent also abstains on them (G2).
- *Why bins for numerical attributes?* Training-quantile bins avoid a Gaussian assumption on skewed amounts and durations; the bin count was tuned on validation.
