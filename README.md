# A Transparent Credit-Screening Assistant

SCSC 471 Integrated Group Mini-Project, Project 8.

An explainable credit-screening agent that combines group-designed lending-policy
rules with learned risk models (Naive Bayes, logistic regression, perceptron,
MLP, all written from first principles in NumPy) and uses search (uniform-cost
search and A*) to generate counterfactual explanations: the smallest realistic set
of attribute changes that would reverse a proposed rejection. The agent never
rejects automatically; every proposed rejection is referred to a human.

**Status:** Phases 1 to 5 complete: all seven components, the integrated agent with
guardrails, the offline demonstration, the final evaluation (5 seeds, bootstrap
intervals, fairness, protected-attribute ablation, counterfactual realism), the report
draft (`report/SCSC471_Project8_Report.docx`) and the presentation material in `docs/`.
Repository: https://github.com/macben-gh/credit-assistant. Still to be supplied by the
group: member names, the brief's exact wording of the eight specific objectives, and the
Appendix B contribution statements (each is marked with a Word comment in the report).

## Setup

Requires Python 3.15.2 (the version used by the group). From the repository root:

```bash
python3.15 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

All package versions are pinned in `requirements.txt`.

## How to run

Regenerate every result, table and figure from scratch:

```bash
.venv/bin/python run_all.py
```

Run the test suite:

```bash
.venv/bin/python -m pytest
```

Run the demonstration (loads saved weights from `models/`; no training; offline):

```bash
.venv/bin/python src/credit_assistant/demo.py
```

```bash
.venv/bin/python src/credit_assistant/demo.py --case borderline --edit duration=12 credit_amount=2500
```

```bash
.venv/bin/python src/credit_assistant/demo.py --interactive
```

Add `--model no_protected` to use the agent trained without protected attributes.

Build the report and the presentation notes from `results/` (after `run_all.py`):

```bash
.venv/bin/python report/build_report.py
```

```bash
.venv/bin/python report/build_docs.py
```

`build_report.py` runs pytest first (outcome in `results/pytest_summary.json`), writes
`report/SCSC471_Project8_Report.docx`, and, when LibreOffice is installed, renders a PDF
copy to fill the table-of-contents page numbers and check the page count
(`report/pagination.json`). Without LibreOffice, update the table of contents in Word (F9).

The raw data are committed in `data/raw/` and verified by SHA-256 on every load,
so both commands work offline. If `data/raw/german.data` is missing, `run_all.py`
downloads it once from UCI.

## Repository layout

| Path | Contents |
|---|---|
| `config.py` | Seed, paths, data source and hashes, cost matrix, split ratios, search budgets |
| `run_all.py` | End-to-end study; writes everything in `results/` and `figures/` |
| `src/credit_assistant/data.py` | Download, hash check, loading, code-book, validation, derived attributes, splits, DIKW table |
| `src/credit_assistant/pipeline.py` | Leak-free one-hot encoding, standardisation and quantile discretisation (fit on training rows only) |
| `src/credit_assistant/rules.py` | Week 4 rule base (illustrative policy) and forward chaining with trace |
| `src/credit_assistant/naive_bayes.py` | Week 4 Naive Bayes in log space with Laplace smoothing |
| `src/credit_assistant/search.py` | Week 3 counterfactual search: action/cost table, UCS, A*, plain-language explanation |
| `src/credit_assistant/timing.py` | Week 1 loop-versus-vector comparisons |
| `src/credit_assistant/design.py` | Week 2 PEAS specification and task-environment table |
| `src/credit_assistant/metrics.py` | Confusion matrix, expected cost, threshold sweep, AUC (more added later) |
| `src/credit_assistant/logistic.py` | Week 5 logistic regression by batch gradient descent |
| `src/credit_assistant/perceptron.py` | Week 6 perceptron (pocket) and LP separability cross-check |
| `src/credit_assistant/mlp.py` | Week 7 one-hidden-layer MLP, hand-derived backpropagation, Adam, early stopping |
| `src/credit_assistant/gradcheck.py` | Central-difference gradient checking |
| `src/credit_assistant/experiments.py` | Grids, validation thresholds and model selection on one split |
| `src/credit_assistant/plots.py` | Shared figure style (300 dpi) |
| `src/credit_assistant/agent.py` | Perceive, reason, act loop; `screen(application) -> Decision`; guardrails; audit log |
| `src/credit_assistant/persistence.py` | Save and load fitted models as JSON |
| `src/credit_assistant/demo.py` | Offline demonstration from saved weights |
| `src/credit_assistant/evaluation.py` | Bootstrap, group fairness metrics, counterfactual realism checks |
| `src/credit_assistant/final_evaluation.py` | Integration and final evaluation (the only code that reads the test set) |
| `tests/` | pytest unit tests and hand-checked cases |
| `data/raw/` | `german.data`, `german.doc`, `SHA256SUMS` |
| `data/processed/splits.json` | Row indices of train/validation/test for seeds 42 to 46 |
| `results/` | CSV and JSON outputs read by the report |
| `figures/` | 300 dpi PNG, named after their report number: `fig1` to `fig4` in the body, `figF1` to `figF4` in Appendix F |
| `models/`, `logs/` | Saved weights and demo applicants; agent audit logs (JSON lines) |
| `report/` | `build_report.py` (report builder), `results_loader.py` (reads `results/`), `docx_helpers.py` (APA formatting), the built `.docx` and its PDF render |
| `docs/` | `demo_script.md`, `demo_dry_run.txt`, `qa_sheet.md`, `teachback/` (seven one-page notes), built by `report/build_docs.py` |

## Data, licence and citation

- Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5NC77 (UCI dataset id 144).
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), confirmed on
  the UCI dataset page on 2026-12-04.
- File used: the symbolic `german.data` (not `german.data-numeric`).
  SHA-256 `b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871`.
- 1,000 applicants, 20 attributes (7 numerical, 13 categorical), no missing values,
  700 good and 300 bad.
- No applicant data are collected; only this public dataset is used.

## Seed and reproducibility

- One global seed, `SEED = 42`, in `config.py`. Every random operation receives a
  seed explicitly and builds its generator with `np.random.default_rng(seed)`; no
  global random state is used.
- The repeated-seed comparison uses `SEEDS = (42, 43, 44, 45, 46)`.

## Cost matrix

Rows are the actual class and columns the predicted class; "positive" means bad (y = 1).

| | Predicted good | Predicted bad |
|---|---|---|
| **Actual good** | 0 | 1 (false positive) |
| **Actual bad** | 5 (false negative) | 0 |

Expected cost per applicant = (5 x FN + 1 x FP) / n. With calibrated probabilities,
approving costs 5p in expectation and rejecting costs (1 - p), so the cost-minimising
rule is to propose rejection when P(bad) > 1/6.

## Division of work

Every commit is labelled by component (for example `week1: ...`, `week5: ...`).
Member A: ONWUEKWE STEPHEN CHIMANKPA (agent, knowledge representation and search): Weeks 1
to 3, the rule base of Week 4, the demonstration; report Sections 1 to 3.

Member B: OKOH CHARLES CHIBUIKE (learning, model selection and evaluation): the pipeline and
Naive Bayes of Week 4, Weeks 5 to 7, the final evaluation; report Sections 4 to 6.

Full statements are in the report's Appendix B (draft, to be confirmed by both members).
Names are set once in `config.py` (`MEMBER_A`, `MEMBER_B`).

## Design decisions

1. **Python version.** Python 3.15.2 at the group's request. Package versions were
   pinned to releases that publish Python 3.15 wheels.
2. **Data download.** Fetched once as the UCI zip archive over HTTPS with the standard
   library, instead of `ucimlrepo`, to avoid a dependency and to keep the exact
   symbolic file. `german.doc` is stored alongside it as the source of the code-book.
   Both hashes are recorded in `config.py` and `data/raw/SHA256SUMS`; loading fails if
   the hash differs.
3. **Target encoding.** `y = 1` for bad (file value 2) and `y = 0` for good (file value 1).
4. **Derived sensitive attributes.** `sex` is derived from Attribute 9 (A92 and A95
   female, A91, A93 and A94 male). `age_group` is "under 25" versus "25 and over". The
   justification (and any source cited for it, verified first) is given in the report. Foreign-worker status (Attribute 20) is
   treated as sensitive. All three stay in the data for fairness evaluation even when
   excluded as model inputs.
5. **Splitting.** Stratified 60/20/20 split with scikit-learn's `train_test_split`
   (allowed for splitting) in two stages: 60% train, then the remaining 40% halved
   into validation and test. `train_test_split` takes an integer `random_state`, so the
   configured seed is passed to it directly. Splits for seeds 42 to 46 are saved in
   `data/processed/splits.json`. Each seed has its own test set, used once, at the end.
   Seed 42 is the canonical split for the saved models, the agent and the demonstration.
6. **Preprocessing.** One-hot encoding over the categories seen in training rows, and
   standardisation with the training mean and population standard deviation (ddof = 0).
   A category not seen in training encodes as an all-zero block; the agent's input
   validation (Week 2 guardrail) decides separately whether to abstain. The 7
   numerical attributes (including the 1 to 4 installment-rate category and residence
   length) are treated as numerical, as in the UCI documentation. An `exclude`
   option removes protected attributes from the inputs for the ablation.
7. **Week 1 timing.** Two real steps were timed, each with pure Python loops and with
   vectorised NumPy, after an `np.allclose` check: (a) encoding all 1,000 records with
   the training-fitted pipeline; (b) the L2-regularised logistic-regression gradient
   over the 600 training rows. Both are reported because they show different things:
   the encoding step is dominated by string handling and gains little, while the
   numerical gradient gains far more. `timeit.repeat` with 7 repeats; reported as mean
   and sample standard deviation of milliseconds per call.
8. **Loops.** Besides epochs, search expansion and the deliberate Week 1 loop versions,
   Python loops are used only for orchestration: iterating over seeds, over the
   hyperparameter grid and over rules during forward chaining. The bootstrap and the
   threshold sweep are vectorised.
9. **Tooling outside the library list.** pytest (tests) and python-docx (report
   generation) are used; neither performs any modelling.
10. **DIKW example.** Row 0 of the file (the record quoted in the brief) is traced
    through all four levels. The Knowledge and Wisdom cells are filled by the agent
    once the rules and models exist; until then they say "Pending" rather than
    showing invented values.
11. **Rule base.** Ten group-designed, illustrative Horn-clause rules (not real bank
    policy) over nine base facts; listed in `results/rules.csv`. Policy limits:
    large amount above 7,500 DM, long term above 36 months (chosen by the group as
    round values that flag a minority of training applicants). Rules R5 and R6 chain
    on earlier conclusions; R6 and R7 conclude `hard_reject`; R8 to R10 conclude
    `refer_for_review`. Two rules with the same conclusion express a disjunction.
    A check that runs on import refuses any rule that depends, directly or through a
    chain, on age, personal status/sex or foreign-worker status. Firing frequencies
    are reported on training and validation rows now and on the test set only in the
    final evaluation.
12. **Forward chaining.** A single-record version returns the firing trace; a version
    vectorised over records (each fact a boolean array) is used for frequencies and
    inside the search. A test asserts both agree on all 1,000 records.
13. **Naive Bayes.** All 20 attributes treated as categorical: code-book position for the
    13 categorical attributes (so the category set does not depend on the data), and
    training-quantile bins for the 7 numerical ones (chosen over Gaussian likelihoods
    because amount and duration are skewed and several numericals are small integer
    scales). Laplace smoothing with alpha = 1. Number of bins selected from {3, 5, 8} by
    validation expected cost at the validation-optimal threshold (ties to fewer bins).
    Cross-checked against scikit-learn's `CategoricalNB` on identical inputs (reference only).
14. **Counterfactual actions.** The default cost table from the brief, with these
    group-reviewable choices: "no savings account / unknown" (A65) is treated as the
    bottom of the savings ladder (A65 to A61 to A62 to A63 to A64); "no checking
    account" (A14) can move to "0 to 200 DM" (A12), as opening an account; a guarantor
    can be added only when there is none (A101 to A103); employment can only increase.
    Housing is classed as slow or costly, but the default cost table gives it no cost,
    so it has no action. Attributes not in the cost table have no actions.
15. **Goal test.** The goal is that the decision would become APPROVE: P(bad) <=
    threshold (the agent proposes rejection when P(bad) > threshold) and no hard-reject
    rule fires. Every goal check re-runs the fitted pipeline and model on the modified
    record.
16. **A* heuristic.** h(s) = max(0, z(s) - z*) / r. For an additive model (Naive Bayes,
    logistic regression) r is computed exactly as the largest logit drop per unit cost
    over every transition each action can make (every integer value for numerical
    actions, up to the larger of the training maximum and the applicant's value). The
    heuristic is then admissible and consistent; a closed set is used.
17. **Temporary scorer for Phase 2.** Naive Bayes (all attributes) with its
    validation-selected bins and threshold. Phase 2 search results are on validation
    applicants; the test set is first used in the final evaluation.
18. **Logistic regression.** Zero initialisation (convex problem). Fixed learning rate
    1 / L, where L = lambda_max(X^T X) / (4n) + lambda is computed once from the
    training matrix before training; this step size guarantees the loss never
    increases. Stopping rule: gradient norm below 1e-6, or 100,000 epochs. L2 grid
    {0, 1e-3, 1e-2, 1e-1, 1, 3, 10}. The grid first ended at 1; because the selected
    value was at the edge, 3 and 10 were added. Validation cost rose again at both,
    so lambda = 1 is an interior choice. Reference: scikit-learn `LogisticRegression`
    with C = 1 / (n lambda).
19. **Calibration caveat.** Strong L2 shrinks predicted probabilities towards the base
    rate (with lambda = 1, validation P(bad) lies between about 0.24 and 0.38), so the
    theoretical 1/6 threshold, which assumes calibrated probabilities, would reject
    everyone. The validation-optimal threshold is used, and both are reported.
20. **Perceptron.** Learning rate 1, zero start, rows visited in a seeded random order
    each epoch, at most 1,000 epochs. The inner loop over rows is Rosenblatt's
    sequential update rule and cannot be vectorised without changing the algorithm;
    end-of-epoch error counts are vectorised. Pocket variant (keep the weights with the
    fewest training errors) is used for prediction; the plain variant is used for the
    separability evidence. Cut-off candidates for the score are the midpoints between
    sorted unique validation scores.
21. **MLP.** tanh hidden layer with Xavier (Glorot) uniform initialisation (tanh is
    smooth, which keeps the gradient check free of kinks), sigmoid output, BCE plus
    L2 on weights only. Hand-written Adam (learning rate 1e-3, beta 0.9 and 0.999),
    batch size 32, at most 500 epochs, early stopping on validation BCE with
    patience 30 and the best weights restored. Grid: hidden units {4, 8, 16} x L2
    {0, 1e-3, 1e-2}; ties go to the earlier grid point (fewer units, then smaller L2).
22. **Gradient check.** Central differences, eps = 1e-5, float64, 16 training rows,
    lambda = 1e-2. Two errors per tensor are reported: the element-wise maximum
    relative error and the norm-based relative error. Element-wise errors near 1e-7
    occur only on elements whose gradient is tiny, where finite-difference rounding
    (absolute error about 1e-11) dominates.
23. **Model selection.** Within each family the configuration with the lowest
    validation expected cost (at its validation-optimal threshold) is kept; across
    families the lowest validation cost wins, with ties going to the more transparent
    family (logistic regression, Naive Bayes, perceptron, MLP). Validation data are
    used for early stopping, thresholds and selection, so validation costs are
    optimistic; only the test set gives an unbiased estimate. A test asserts that
    scrambling the test rows changes nothing in selection.
24. **Agent decision logic.** A rejection is proposed when the risk score exceeds the
    threshold or a hard-reject rule fires; it is always output as REFER-TO-HUMAN.
    A refer-for-review rule, or a score within +/-0.01 of the threshold (one step of
    the threshold grid, the resolution at which the threshold was chosen), also refers.
    Otherwise the agent approves.
25. **Input validation.** The agent abstains on a missing attribute, a code outside the
    code-book, a category never seen in training, a non-integer numerical value, or a
    numerical value outside the training minimum and maximum. This includes age,
    which is not a model input in the ablation agent but is still checked.
26. **Which agent.** The selection rule chose logistic regression with all 20
    attributes. Both variants are saved (`models/agent_model_all_attributes.json`,
    `models/agent_model_no_protected.json`) and evaluated; `models/agent_model.json`
    is the all-attributes model. Which one to deploy is a group decision informed by
    the ablation results.
27. **Persistence.** Models are stored as JSON (pipeline state, weights, threshold,
    input ranges and categories, metadata); no pickle. A test checks that a reloaded
    model gives identical predictions.
28. **Evaluation definitions.** For cost and error rates, a proposed rejection counts
    as "predicted bad". In the 5-seed table the "agent" row is the selected model plus
    the hard-reject rules, re-selected on each seed's validation data (the input
    guardrail is not applied there); the seed-42 decision file and summary use the
    full agent, where 4 abstentions are counted as predicted bad. Bootstrap: 1,000
    resamples of the test rows with seed 42, percentile 95% intervals. Fairness groups:
    age under 25 versus 25 and over; sex derived from Attribute 9. Foreign-worker
    status is not reported as a group metric because only 37 of 1,000 applicants are
    not foreign workers (about 7 per test set).
29. **Counterfactual plausibility.** Euclidean distance, in the model's transformed
    feature space, from each counterfactual to the nearest training applicant the
    model would approve, divided by the median nearest-neighbour distance among those
    approved training applicants. A ratio near 1 means the counterfactual looks like a
    typical approved applicant. Every counterfactual is also re-checked independently
    against all mutability, ladder and range rules.
30. **Demo applicants.** Chosen from the validation set (not the test set): the
    lowest-risk approval, the case closest to the threshold with no policy rule firing,
    and the median-cost proposed rejection with a counterfactual.
31. **Report built from results.** The report and the presentation notes are generated
    by `report/build_report.py` and `report/build_docs.py`, which read every number from
    `results/` (and design parameters from `config.py`). No number is typed in by hand.
    The test count comes from `results/pytest_summary.json`, written by the builder.
32. **Figure numbering and Appendix F.** To keep the report body within 14 pages, four
    training and diagnostic figures (logistic-regression loss, perceptron errors, MLP
    loss, counterfactual-cost histogram) moved to an added Appendix F; files are named
    after their report numbers (`fig1` to `fig4`, `figF1` to `figF4`). The brief lists
    appendices A to E; Appendix F follows them so those labels are unchanged. To be
    confirmed with the supervisor.
33. **Specific objectives.** The brief's own list of eight specific objectives was not
    available; the report states eight measurable objectives (one per week plus
    integration and evaluation) and flags them for replacement with the brief's wording.
34. **References.** Every reference was checked online before use. Wachter et al. is
    cited as 2018 (Harvard Journal of Law & Technology), not 2017 as in the brief (the
    arXiv preprint year). Elkan (2001) pages follow the IJCAI listing (973 to 977);
    other copies give 973 to 978, flagged in the report. Groemping's report and the
    South German Credit data set are cited as 2019a and 2019b.
35. **Counterfactual goal versus the uncertainty band.** The search goal is a score at
    or below the threshold, as the brief specifies, while guardrail G4 refers scores
    within +/-0.01 of the threshold. A counterfactual can therefore move an applicant
    from proposed rejection to a review referral rather than to approval (seen in the
    demo). This is reported in the report and the demo script; setting the search goal at
    threshold minus band is recommended but was not changed without the group's decision.
36. **Phase 4 open questions.** Applied as recommended: both agent variants are
    presented and neither is recommended for automated use; the +/-0.01 band is kept and
    its effect reported; cost-table realism is treated as a limitation.
