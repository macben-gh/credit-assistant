# Week 3: Counterfactual search with UCS and A* (search.py)

**What it does.** Finds the cheapest set of actionable changes (smaller loan or term, lower installment rate, more savings or checking balance, a guarantor, longer employment) that brings the risk score to the threshold with no hard-reject rule.

**Why it was designed this way.** States live in the original attribute space so explanations are readable; immutable and protected attributes have no actions; each goal test reruns the same pipeline. A* uses h = max(0, z - z*)/r, exact for additive scorers, so it is admissible and consistent.

**How it was verified.** A* vs UCS on every proposed rejection; two hand-traced cases in tests/test_search.py; an independent constraint re-check in evaluation.py.

**Key result.** 0 cost differences in 95 test cases; median nodes 9 (A*) vs 40 (UCS); found 93.5%; protected unchanged 100%.

**Likely examiner questions**

- *What if the model were the MLP?* No additive bound: r would have to be estimated with a margin and admissibility would not be proven; we would check it against UCS.
- *Why a cost cap?* To bound effort and refuse unrealistic changes; cap 15, nodes 20,000.
- *Weakness of the cost table?* It prices steps, not the total change: a 60 to 6 month term cut is allowed.
