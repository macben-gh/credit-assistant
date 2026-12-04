# Examiner Q&A sheet

27 likely questions with short model answers. Numbers are read from `results/`. Either member may be asked any question.

**1. [Data] Why the symbolic german.data file and not the numeric one?**

The symbolic codes (A11, A34 ...) keep the meaning we need for rules, explanations and the code-book; the numeric file has dummy-coded columns with no labels.

**2. [Data] How did you prevent leakage?**

Every fitted step (encoder categories, means and SDs, Naive Bayes counts and bins, thresholds, hyperparameters, model family) used training or validation rows only; the test rows were read once in the final evaluation. A unit test checks the fitted statistics equal those of the training rows, and another scrambles the test labels and checks selection is unchanged.

**3. [Data] Why split age at 25?**

The brief prescribed it; it separates applicants early in their credit history and keeps the younger group large enough for intervals (149 applicants). The bad rate was 40.9% under 25 against 28.1%.

**4. [Week 1] What did vectorisation buy you?**

np.allclose confirmed equal outputs. The gradient was 159 times faster, but encoding only 2.7 times, because it is dominated by string comparisons. Times vary per run; the report quotes results/timing.csv.

**5. [Week 2] Why is the environment partially observable and stochastic?**

The record omits income, other debts and future shocks, so the same profile can repay or default.

**6. [Week 2] Which guardrails did you implement and how are they tested?**

G1 no automated rejection (only APPROVE or REFER), G2 input validation makes the agent abstain, G3 protected attributes frozen in counterfactuals with an assertion, G4 a +/-0.01 uncertainty band. Each has a unit test in tests/test_agent.py that fires it on a crafted input.

**7. [Week 3] Why is your A* heuristic admissible?**

h = max(0, z - z*)/r, where r is the largest logit drop per unit cost of any single action. For an additive scorer r is computed exactly over every value, so no path can reduce the logit faster than r per unit cost and h never overestimates. It is also consistent.

**8. [Week 3] How do you know A* found optimal counterfactuals?**

On all 95 test cases A* returned the same cost as uniform-cost search (0 differences), with median nodes 9 vs 40. Two hand-traced cases are in tests/test_search.py.

**9. [Week 3] What happens when no counterfactual exists within budget?**

The search stops at the cost cap (15) or node cap and the explanation says so. Found rate: 93.5% of proposed rejections.

**10. [Week 4] Show a chained inference in your rules.**

R1 or R2 derive large_exposure; R5 uses it to derive unsecured_exposure; R6 uses that with weak_liquidity (from R4) to conclude hard_reject.

**11. [Week 4] How do you guarantee no rule discriminates?**

No rule condition uses age, sex/personal status or foreign-worker status; an import-time check walks every rule back to its base attributes and fails if a protected one appears.

**12. [Week 4] How did you verify Naive Bayes?**

Against scikit-learn's CategoricalNB on identical inputs (reference only): maximum probability difference 1.6e-15.

**13. [Week 5] Why did the 1/6 threshold not work?**

1/6 is optimal only for calibrated probabilities. With lambda = 1 the scores were squeezed into a narrow band, so 1/6 rejected every validation applicant (cost 0.700); the validation-optimal 0.3 gave 0.355.

**14. [Week 5] How did you choose the learning rate?**

Fixed step 1/L, with L = lambda_max(X'X)/(4n) + lambda, a bound on the curvature; this guarantees the loss never increases. It converged in 353 epochs and matched scikit-learn to 1.6e-06.

**15. [Week 6] Is the data linearly separable?**

No. The perceptron never reached zero errors in 1,000 epochs (best 131 of 600), and the LP feasibility test was infeasible.

**16. [Week 6] How do you use a perceptron in a cost-sensitive setting?**

Its output is a score, not a probability, so its cut-off was chosen on validation data by expected cost over the midpoints of the sorted scores.

**17. [Week 7] Your gradient check missed the 1e-7 aim. Is backpropagation wrong?**

Worst element-wise relative error was 2.42e-07 in W1 but its absolute error was 3.4e-11 and the norm-relative error 7.5e-11. The large ratio comes from entries with tiny gradients; a bug would give errors above 1e-5 across many entries.

**18. [Week 7] Why did the MLP not beat logistic regression?**

1,000 rows and mostly additive structure leave little for a hidden layer to learn. Test cost 0.576 vs 0.590, both with SD about 0.06: indistinguishable.

**19. [Integration] Why logistic regression as the agent's model when Naive Bayes had lower mean test cost?**

Selection must use validation only: LR had the lowest validation cost at seed 42. On test the families overlap (NB 0.565, LR 0.590), and LR is the most transparent and gives an exact A* heuristic.

**20. [Integration] What share of applicants goes to a human, and is that acceptable?**

65.5% at seed 42; 54 were inside the uncertainty band. High, but the system is decision support, and the share is a cost a lender would have to weigh.

**21. [Fairness] Is the agent fair by age?**

No. The under-25 minus 25-and-over FPR difference was 0.331 [0.122, 0.554], excluding zero. We report it rather than hide it.

**22. [Fairness] Should protected attributes be model inputs?**

Removing them lowered the five-seed mean age FPR gap from 0.242 to 0.156, but mainly by rejecting more older good applicants, and referrals rose. Proxies remain, so dropping inputs is not a fix; outcomes must be monitored.

**23. [Fairness] Is recourse equal?**

No: counterfactuals were found for 84.6% of under-25 vs 97.0% of older applicants, at mean cost 5.50 vs 4.88.

**24. [Week 3] If the applicant follows the counterfactual, are they approved?**

Not always. The goal is a score at or below the threshold, but scores within +/-0.01 of it are referred by the uncertainty band (G4). In the demo the term cut moves the case from proposed rejection to a review referral. Setting the search goal at threshold minus band would align the two; we report rather than hide the mismatch.

**25. [Ethics] Are your counterfactuals realistic?**

All respect every constraint and leave protected attributes unchanged; median plausibility ratio 1.11. But the cost table prices steps, so a 60 to 6 month cut is allowed; that is why we recommend officer review and a cap on single changes.

**26. [Data] What are the dataset's limitations?**

1970s German data; bad class oversampled; coding errors documented by Groemping (2019) with a corrected South German Credit release; Attribute 9 confounds sex with marital status and has no single women.

**27. [Reproducibility] How would I reproduce your numbers?**

pip install -r requirements.txt; python run_all.py (seed 42 in config.py, seeds 42 to 46 for repeats); python -m pytest (102 tests pass). Every report number is read from results/.
