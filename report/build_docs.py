"""Build the presentation notes in docs/ from results/:

    docs/demo_script.md        10-minute demonstration script (Members A and B)
    docs/demo_dry_run.txt      output of the offline demo, for rehearsal
    docs/qa_sheet.md           examiner questions with short model answers
    docs/teachback/week*.md    seven one-page teach-back notes

    python report/build_docs.py            # after python run_all.py

Numbers are read from results/ through results_loader, as in the report.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import results_loader as L  # noqa: E402

import config  # noqa: E402
from credit_assistant import experiments  # noqa: E402

DOCS = L.ROOT / "docs"
num, pct = L.num, L.pct


def plain(s: str) -> str:
    """Markdown has no superscript tags: turn report markup into plain text."""
    return s.replace("<sup>", "^").replace("</sup>", "").replace("<i>", "").replace("</i>", "")


def facts(R) -> dict:
    ds, sel, ag = R["dataset_summary"], R["selected_model"], R["agent_summary_test"]
    a, an = ag["all_attributes"], ag["no_protected"]
    st, lt, ps, gc, nb = (R["search_summary_test"], R["logistic_training"], R["perceptron_separability"],
                          R["gradient_check"], R["nb_selected"])
    tim = L.timing_rows(R)
    rl, rln = L.realism(R, "all_attributes"), L.realism(R, "no_protected")
    fa = lambda v, at, g: L.fair(R, v, at, g)  # noqa: E731
    au, ad, su = fa("all_attributes", "age_group", "diff"), fa("no_protected", "age_group", "diff"), \
        fa("all_attributes", "sex", "diff")
    u25, o25, o25n = (fa("all_attributes", "age_group", "under_25"), fa("all_attributes", "age_group", "25_plus"),
                      fa("no_protected", "age_group", "25_plus"))
    c = {m: L.comp(R, "all_attributes", m) for m in ("logistic_regression", "naive_bayes", "perceptron", "mlp",
                                                    "agent", "baseline_reject_all", "baseline_approve_all")}
    cn = {m: L.comp(R, "no_protected", m) for m in ("logistic_regression", "naive_bayes", "perceptron", "mlp", "agent")}
    g = R["model_grid_val"]
    lr_theory = g[(g.variant == "all_attributes") & (g.model == "logistic_regression")
                  & (g.config == repr(sel["all_attributes"]["config"])) & (g.threshold_kind == "theoretical_1/6")].iloc[0]
    ag42 = L.seed42(R, "all_attributes", "agent")
    gall, gnp = L.gaps5(R, "all_attributes", "age_group"), L.gaps5(R, "no_protected", "age_group")
    ru, ro = L.recourse(R, "all_attributes", "age_group", "under_25"), L.recourse(R, "all_attributes", "age_group", "25_plus")
    worst = max(gc["mlp"].values(), key=lambda d: d["max_rel_error"])
    seeds = L.selected_by_seed(R, "all_attributes")
    T = __import__("json").loads((config.RESULTS / "pytest_summary.json").read_text())
    ex = R["counterfactual_examples_test"]
    return dict(**locals())


# ============================================================================ demo script
def demo_script(F) -> str:
    a, an, st, c, rl = F["a"], F["an"], F["st"], F["c"], F["rl"]
    au, ad, su, gw = F["au"], F["ad"], F["su"], F["gc"]["mlp"]["W1"]
    return f"""# Demonstration script (10 minutes)

Project 8: A Transparent Credit-Screening Assistant.
Member A: {config.MEMBER_A}. Member B: {config.MEMBER_B}.

Every number below is read from `results/`
(regenerate with `python run_all.py`, then `python report/build_docs.py`). Live numbers on screen
come from the saved model; `docs/demo_dry_run.txt` shows the expected output for rehearsal.

**Before the session**
- Open a terminal in the repository root with the virtual environment active. No network is needed.
- Have open: `figures/fig1_architecture.png`, `figures/fig3_model_comparison_5seeds.png`,
  `figures/fig4_fairness_agent.png`, `results/gradient_check.txt`, `results/counterfactual_realism_test.csv`.
- Rehearse once with a stopwatch. If the live run fails, show `docs/demo_dry_run.txt`.

---

## 0:00 to 1:00 Problem and PEAS (Member A)

> "Automated credit screening is fast and consistent, but a rejection affects someone's access to
> credit. Our agent screens German Credit applicants with policy rules, a learned risk score and a
> search for counterfactual explanations, and it never rejects anyone by itself: every proposed
> rejection goes to a human."

Show Figure 1 and walk through PEAS in one sentence each:
- **Performance:** expected cost with a 5:1 penalty for approving a bad applicant, group error-rate gaps,
  counterfactual validity and cost, referral share.
- **Environment:** a stream of applications, the group-designed lending policy, the human reviewer.
  Partially observable and stochastic, episodic, static, discrete, single-agent, known.
- **Actuators:** APPROVE or REFER-TO-HUMAN, an explanation, an audit-log entry.
- **Sensors:** the 20-attribute record, validated against the code-book and the training ranges.

## 1:00 to 4:00 Live run of three applicants (Member A)

```bash
python src/credit_assistant/demo.py
```

1. **Clear approval.** Point at: risk score below the threshold {F['sel']['all_attributes']['threshold']},
   no rules fired, APPROVE, audit id.
2. **Borderline case.** Point at: score just under the threshold, so guardrail G4 (the +/-{a['band']} band)
   refers it. "The agent is not sure, so a human decides."
3. **Rejection with counterfactual.** Point at: proposed rejection, REFER-TO-HUMAN (guardrail G1), the
   counterfactual ("changing the duration ... would change the decision"), and that age, sex and
   foreign-worker status were never changed (G3).

Live edit (about 40 seconds): apply the counterfactual. The proposed rejection disappears, but the new
score lands just under the threshold, inside the +/-{a['band']} band, so the agent still refers the case
for review rather than approving it. Say this openly: "the search targets the threshold, not the edge of
the uncertainty band; aligning the two is one of our recommended changes." (See `docs/demo_dry_run.txt`.)

```bash
python src/credit_assistant/demo.py --case rejection_with_counterfactual --edit duration=12
```

Optional, if time allows, show input validation (G2) with an impossible amount:

```bash
python src/credit_assistant/demo.py --case clear_approval --edit credit_amount=99999
```

## 4:00 to 6:00 Model comparison and gradient check (Member B)

Show Figure 3 (Table 8 in the report).
- Test cost over seeds 42 to 46, mean (SD): logistic regression {num(c['logistic_regression'].expected_cost_mean)}
  ({num(c['logistic_regression'].expected_cost_std)}), Naive Bayes {num(c['naive_bayes'].expected_cost_mean)}
  ({num(c['naive_bayes'].expected_cost_std)}), perceptron {num(c['perceptron'].expected_cost_mean)}
  ({num(c['perceptron'].expected_cost_std)}), MLP {num(c['mlp'].expected_cost_mean)}
  ({num(c['mlp'].expected_cost_std)}), agent {num(c['agent'].expected_cost_mean)}
  ({num(c['agent'].expected_cost_std)}). Refer-everyone baseline {num(c['baseline_reject_all'].expected_cost_mean, 2)}.
- Message: "The models are statistically indistinguishable; the selected family changed with the seed.
  We kept logistic regression at seed {config.SEED} because it was best on validation and is the most transparent."
- Why the 1/6 threshold failed: regularised scores were squeezed, so 1/6 rejected everyone on validation
  (cost {num(F['lr_theory'].expected_cost)}); the validation-optimal threshold gave
  {num(F['sel']['all_attributes']['val_expected_cost'])}.

Open `results/gradient_check.txt`:
- Central differences, eps = 1e-5, float64, L2 on. Worst element-wise relative error {gw['max_rel_error']:.3e} (W1),
  norm-relative errors about 1e-10 or smaller. "Above the 1e-7 aim but far below the 1e-5 bug level; the
  worst entries have tiny gradients, so rounding dominates the ratio."
- Perceptron: never reached zero errors in {F['ps']['perceptron_max_epochs']:,} epochs and the LP was infeasible:
  not linearly separable.

## 6:00 to 8:00 Fairness, counterfactual realism and ablation (Member B)

Show Figure 4 (Table 9).
- With all attributes, good applicants under 25 were proposed for rejection at {pct(F['u25'].fpr)} vs
  {pct(F['o25'].fpr)} for 25 and over: difference {num(au.fpr)} [{num(au.fpr_ci_low)}, {num(au.fpr_ci_high)}],
  excluding zero.
- Sex FPR difference {num(su.fpr)} [{num(su.fpr_ci_low)}, {num(su.fpr_ci_high)}]: just includes zero.
- Ablation (no age, sex/status or foreign worker as inputs): age difference {num(ad.fpr)}
  [{num(ad.fpr_ci_low)}, {num(ad.fpr_ci_high)}], but mainly because the 25-and-over FPR rose to
  {num(F['o25n'].fpr)}; referrals rose from {pct(a['referral_share'])} to {pct(an['referral_share'])}.
  Five-seed mean age FPR gap {num(F['gall'].gap_fpr_mean)} vs {num(F['gnp'].gap_fpr_mean)}.
- Small groups: only {int(F['u25'].n)} test applicants under 25, so intervals are wide.

Counterfactual realism (Table 11):
- Found for {pct(rl.success_rate)} of proposed rejections; mean cost {num(rl.mean_cost, 2)};
  {num(rl.mean_attributes_changed, 2)} attributes changed; protected unchanged {pct(rl.share_protected_unchanged, 0)};
  all constraints met {pct(rl.share_all_constraints_ok, 0)}.
- A* vs UCS: {st['n_cost_differs']} cost differences in {st['n_rejected_test']} cases, median nodes
  {st['nodes_expanded_median']['astar']:.0f} vs {st['nodes_expanded_median']['ucs']:.0f}.
- Unequal recourse: found for {pct(F['ru'].success_rate)} of under-25 vs {pct(F['ro'].success_rate)} of older applicants.

## 8:00 to 10:00 Limitations and safeguards (both)

**Member A, limitations (about 50 seconds)**
- 1970s German data, bad class oversampled to 30%, known coding errors (Groemping, 2019); Attribute 9 mixes
  sex with marital status and has no single women.
- 200 test applicants per seed: wide intervals, and the model ranking changed with the seed.
- Rules and step costs are group-designed and illustrative; one counterfactual asked for a {L.largest_term_cut(F['R'])} term cut.
- Scores are not calibrated probabilities.

**Member B, safeguards (about 50 seconds)**
1. Human final decision on every proposed rejection; no automated use.
2. Monitor FPR by age group and sex on every batch.
3. Dropping protected inputs is not a fairness fix; measure outcomes both ways.
4. Recalibrate before quoting probabilities; set thresholds on fresh data.
5. Officer review of counterfactuals and a cap on single changes.
6. Report recourse by group; revalidate on corrected or current data.

**Close (both, 10 seconds):** "Not a better classifier, but a transparent, testable process whose weaknesses
are measured and visible. Thank you."
"""


# ============================================================================ Q&A
def qa_sheet(F) -> str:
    a, st, c, rl, lt, ps, nb = F["a"], F["st"], F["c"], F["rl"], F["lt"], F["ps"], F["nb"]
    tim, au, gw = F["tim"], F["au"], F["gc"]["mlp"]["W1"]
    qa = [
        ("Data", "Why the symbolic german.data file and not the numeric one?",
         "The symbolic codes (A11, A34 ...) keep the meaning we need for rules, explanations and the code-book; the "
         "numeric file has dummy-coded columns with no labels."),
        ("Data", "How did you prevent leakage?",
         "Every fitted step (encoder categories, means and SDs, Naive Bayes counts and bins, thresholds, "
         "hyperparameters, model family) used training or validation rows only; the test rows were read once in "
         "the final evaluation. A unit test checks the fitted statistics equal those of the training rows, and "
         "another scrambles the test labels and checks selection is unchanged."),
        ("Data", "Why split age at 25?",
         f"The brief prescribed it; it separates applicants early in their credit history and keeps the younger "
         f"group large enough for intervals ({F['ds']['age_group_counts']['under_25']} applicants). The bad rate was "
         f"{pct(F['ds']['bad_rate_by_age_group']['under_25'])} under 25 against "
         f"{pct(F['ds']['bad_rate_by_age_group']['25_plus'])}."),
        ("Week 1", "What did vectorisation buy you?",
         f"np.allclose confirmed equal outputs. The gradient was {tim['gradient']['speedup']:.0f} times faster, but "
         f"encoding only {tim['encode']['speedup']:.1f} times, because it is dominated by string comparisons. Times vary "
         "per run; the report quotes results/timing.csv."),
        ("Week 2", "Why is the environment partially observable and stochastic?",
         "The record omits income, other debts and future shocks, so the same profile can repay or default."),
        ("Week 2", "Which guardrails did you implement and how are they tested?",
         f"G1 no automated rejection (only APPROVE or REFER), G2 input validation makes the agent abstain, G3 "
         f"protected attributes frozen in counterfactuals with an assertion, G4 a +/-{a['band']} uncertainty band. "
         "Each has a unit test in tests/test_agent.py that fires it on a crafted input."),
        ("Week 3", "Why is your A* heuristic admissible?",
         "h = max(0, z - z*)/r, where r is the largest logit drop per unit cost of any single action. For an "
         "additive scorer r is computed exactly over every value, so no path can reduce the logit faster than r per "
         "unit cost and h never overestimates. It is also consistent."),
        ("Week 3", "How do you know A* found optimal counterfactuals?",
         f"On all {st['n_rejected_test']} test cases A* returned the same cost as uniform-cost search "
         f"({st['n_cost_differs']} differences), with median nodes {st['nodes_expanded_median']['astar']:.0f} vs "
         f"{st['nodes_expanded_median']['ucs']:.0f}. Two hand-traced cases are in tests/test_search.py."),
        ("Week 3", "What happens when no counterfactual exists within budget?",
         f"The search stops at the cost cap ({config.SEARCH_COST_CAP}) or node cap and the explanation says so. "
         f"Found rate: {pct(rl.success_rate)} of proposed rejections."),
        ("Week 4", "Show a chained inference in your rules.",
         "R1 or R2 derive large_exposure; R5 uses it to derive unsecured_exposure; R6 uses that with weak_liquidity "
         "(from R4) to conclude hard_reject."),
        ("Week 4", "How do you guarantee no rule discriminates?",
         "No rule condition uses age, sex/personal status or foreign-worker status; an import-time check walks every "
         "rule back to its base attributes and fails if a protected one appears."),
        ("Week 4", "How did you verify Naive Bayes?",
         f"Against scikit-learn's CategoricalNB on identical inputs (reference only): maximum probability difference "
         f"{nb['reference_check']['max_abs_diff_val_proba']:.1e}."),
        ("Week 5", "Why did the 1/6 threshold not work?",
         f"1/6 is optimal only for calibrated probabilities. With lambda = {F['sel']['all_attributes']['config']['lam']:g} the "
         f"scores were squeezed into a narrow band, so 1/6 rejected every validation applicant (cost "
         f"{num(F['lr_theory'].expected_cost)}); the validation-optimal {F['sel']['all_attributes']['threshold']} gave "
         f"{num(F['sel']['all_attributes']['val_expected_cost'])}."),
        ("Week 5", "How did you choose the learning rate?",
         f"Fixed step 1/L, with L = lambda_max(X'X)/(4n) + lambda, a bound on the curvature; this guarantees the loss "
         f"never increases. It converged in {lt['epochs']} epochs and matched scikit-learn to "
         f"{lt['max_abs_diff_val_proba']:.1e}."),
        ("Week 6", "Is the data linearly separable?",
         f"No. The perceptron never reached zero errors in {ps['perceptron_max_epochs']:,} epochs (best "
         f"{ps['perceptron_min_end_of_epoch_errors']} of {ps['n_train']}), and the LP feasibility test was infeasible."),
        ("Week 6", "How do you use a perceptron in a cost-sensitive setting?",
         "Its output is a score, not a probability, so its cut-off was chosen on validation data by expected cost "
         "over the midpoints of the sorted scores."),
        ("Week 7", "Your gradient check missed the 1e-7 aim. Is backpropagation wrong?",
         f"Worst element-wise relative error was {gw['max_rel_error']:.2e} in W1 but its absolute error was "
         f"{gw['max_abs_error']:.1e} and the norm-relative error {gw['norm_rel_error']:.1e}. The large ratio comes from "
         "entries with tiny gradients; a bug would give errors above 1e-5 across many entries."),
        ("Week 7", "Why did the MLP not beat logistic regression?",
         f"1,000 rows and mostly additive structure leave little for a hidden layer to learn. Test cost "
         f"{num(c['mlp'].expected_cost_mean)} vs {num(c['logistic_regression'].expected_cost_mean)}, both with SD about "
         f"{num(c['mlp'].expected_cost_std, 2)}: indistinguishable."),
        ("Integration", "Why logistic regression as the agent's model when Naive Bayes had lower mean test cost?",
         f"Selection must use validation only: LR had the lowest validation cost at seed {config.SEED}. On test the "
         f"families overlap (NB {num(c['naive_bayes'].expected_cost_mean)}, LR {num(c['logistic_regression'].expected_cost_mean)}), "
         "and LR is the most transparent and gives an exact A* heuristic."),
        ("Integration", "What share of applicants goes to a human, and is that acceptable?",
         f"{pct(a['referral_share'])} at seed {config.SEED}; {a['referred_by_uncertainty_band']} were inside the uncertainty "
         "band. High, but the system is decision support, and the share is a cost a lender would have to weigh."),
        ("Fairness", "Is the agent fair by age?",
         f"No. The under-25 minus 25-and-over FPR difference was {num(au.fpr)} [{num(au.fpr_ci_low)}, "
         f"{num(au.fpr_ci_high)}], excluding zero. We report it rather than hide it."),
        ("Fairness", "Should protected attributes be model inputs?",
         f"Removing them lowered the five-seed mean age FPR gap from {num(F['gall'].gap_fpr_mean)} to "
         f"{num(F['gnp'].gap_fpr_mean)}, but mainly by rejecting more older good applicants, and referrals rose. "
         "Proxies remain, so dropping inputs is not a fix; outcomes must be monitored."),
        ("Fairness", "Is recourse equal?",
         f"No: counterfactuals were found for {pct(F['ru'].success_rate)} of under-25 vs {pct(F['ro'].success_rate)} of "
         f"older applicants, at mean cost {num(F['ru'].mean_cost_found, 2)} vs {num(F['ro'].mean_cost_found, 2)}."),
        ("Week 3", "If the applicant follows the counterfactual, are they approved?",
         f"Not always. The goal is a score at or below the threshold, but scores within +/-{a['band']} of it are referred "
         "by the uncertainty band (G4). In the demo the term cut moves the case from proposed rejection to a review "
         "referral. Setting the search goal at threshold minus band would align the two; we report rather than hide "
         "the mismatch."),
        ("Ethics", "Are your counterfactuals realistic?",
         f"All respect every constraint and leave protected attributes unchanged; median plausibility ratio "
         f"{num(rl.median_plausibility_ratio, 2)}. But the cost table prices steps, so a {L.largest_term_cut(F['R'])} cut is allowed; "
         "that is why we recommend officer review and a cap on single changes."),
        ("Data", "What are the dataset's limitations?",
         "1970s German data; bad class oversampled; coding errors documented by Groemping (2019) with a corrected South "
         "German Credit release; Attribute 9 confounds sex with marital status and has no single women."),
        ("Reproducibility", "How would I reproduce your numbers?",
         f"pip install -r requirements.txt; python run_all.py (seed {config.SEED} in config.py, seeds "
         f"{config.SEEDS[0]} to {config.SEEDS[-1]} for repeats); python -m pytest ({F['T']['passed']} tests pass). Every report "
         "number is read from results/."),
    ]
    out = ["# Examiner Q&A sheet", "", f"{len(qa)} likely questions with short model answers. Numbers are read "
           "from `results/`. Either member may be asked any question.", ""]
    for k, (area, q, ans) in enumerate(qa, 1):
        out += [f"**{k}. [{area}] {q}**", "", ans, ""]
    return "\n".join(out)


# ============================================================================ teach-back
def teachback(F) -> dict:
    a, st, c, rl, lt, ps, nb, tim = F["a"], F["st"], F["c"], F["rl"], F["lt"], F["ps"], F["nb"], F["tim"]
    gw = F["gc"]["mlp"]["W1"]
    pages = {}

    def page(title, what, why, verify, result, qas):
        s = [f"# {title}", "", "**What it does.** " + what, "", "**Why it was designed this way.** " + why, "",
             "**How it was verified.** " + verify, "", "**Key result.** " + result, "", "**Likely examiner questions**", ""]
        for q, ans in qas:
            s += [f"- *{q}* {ans}"]
        return "\n".join(s) + "\n"

    pages["week1_dikw_vectorisation.md"] = page(
        "Week 1: DIKW and vectorisation (data.py, timing.py)",
        "Maps the project onto Data (raw codes in german.data), Information (decoded, validated features), Knowledge "
        "(rules and model parameters) and Wisdom (the cost-sensitive decision, counterfactual and referral), tracing row 0 "
        "through all four. Times two real steps, encoding all 1,000 records and the logistic-regression gradient, "
        "as pure Python loops and as NumPy.",
        "DIKW shows where each component adds meaning. Two timing steps were used because encoding alone gave only a small "
        "speed-up, and the gradient is the step that runs thousands of times in training.",
        f"np.allclose on both pairs of outputs; timeit with {config.TIMING_REPEATS} repeats; unit tests in "
        "tests/test_timing.py and tests/test_data.py (code-book, hash, DIKW).",
        f"Speed-up {tim['gradient']['speedup']:.0f}x for the gradient, {tim['encode']['speedup']:.1f}x for encoding "
        "(results/timing.csv; varies per run).",
        [("Why is encoding so much less accelerated?", "It is dominated by string comparisons against category codes, "
          "which NumPy cannot vectorise as well as arithmetic."),
         ("Where are the model weights in DIKW?", "Knowledge, alongside the rules: they are general patterns learned from data."),
         ("What makes a decision Wisdom rather than Knowledge?", "It applies knowledge under the cost matrix and the "
          "guardrails to a specific case and chooses an action (approve or refer).")])

    pages["week2_agent_peas.md"] = page(
        "Week 2: Agent, PEAS and guardrails (design.py, agent.py)",
        "Specifies the agent with PEAS and a task-environment table, and implements screen(application): perceive "
        "(validate), reason (rules, risk score, threshold, counterfactual search), act (APPROVE or REFER-TO-HUMAN, "
        "explanation, JSON-lines audit entry).",
        "A single loop makes every decision traceable. Guardrails encode the ethics requirements in code, so they "
        "cannot be skipped: G1 no automated rejection, G2 abstain on invalid input, G3 protected attributes frozen, "
        "G4 uncertainty band.",
        "One unit test per guardrail fires it on a crafted input (tests/test_agent.py); a test checks the audit log; "
        "the demo runs offline from saved weights.",
        f"Seed {config.SEED} test: {a['decisions']['APPROVE']} approved, {a['decisions']['REFER-TO-HUMAN']} referred "
        f"({pct(a['referral_share'])}); {a['abstained']} abstentions; bad rate among approved "
        f"{pct(a['bad_rate_among_approved'])}.",
        [("Why not let the agent reject?", "Rejection harms the applicant and the models are uncertain; a human is "
          "accountable for every adverse decision."),
         ("Why is the referral share so high?", f"Proposed rejections plus {a['referred_by_uncertainty_band']} "
          "uncertainty-band cases; the scores are compressed near the threshold."),
         ("Is the environment episodic?", "Yes: each application is screened independently and does not change the next.")])

    pages["week3_search.md"] = page(
        "Week 3: Counterfactual search with UCS and A* (search.py)",
        "Finds the cheapest set of actionable changes (smaller loan or term, lower installment rate, more savings or "
        "checking balance, a guarantor, longer employment) that brings the risk score to the threshold with no "
        "hard-reject rule.",
        "States live in the original attribute space so explanations are readable; immutable and protected attributes "
        "have no actions; each goal test reruns the same pipeline. A* uses h = max(0, z - z*)/r, exact for additive "
        "scorers, so it is admissible and consistent.",
        f"A* vs UCS on every proposed rejection; two hand-traced cases in tests/test_search.py; an independent "
        "constraint re-check in evaluation.py.",
        f"{st['n_cost_differs']} cost differences in {st['n_rejected_test']} test cases; median nodes "
        f"{st['nodes_expanded_median']['astar']:.0f} (A*) vs {st['nodes_expanded_median']['ucs']:.0f} (UCS); found "
        f"{pct(rl.success_rate)}; protected unchanged {pct(rl.share_protected_unchanged, 0)}.",
        [("What if the model were the MLP?", "No additive bound: r would have to be estimated with a margin and "
          "admissibility would not be proven; we would check it against UCS."),
         ("Why a cost cap?", f"To bound effort and refuse unrealistic changes; cap {config.SEARCH_COST_CAP}, nodes "
          f"{config.SEARCH_NODE_CAP:,}."),
         ("Weakness of the cost table?", f"It prices steps, not the total change: a {L.largest_term_cut(F['R'])} term cut is allowed.")])

    pages["week4_rules_pipeline_nb.md"] = page(
        "Week 4: Rules, leak-free pipeline and Naive Bayes (rules.py, pipeline.py, naive_bayes.py)",
        f"{len(F['R']['rules'])} illustrative Horn-clause policy rules forward-chained to a fixed point with a trace; a "
        "Pipeline fitted on training rows that one-hot encodes, standardises and bins; categorical Naive Bayes with "
        "Laplace smoothing in log space.",
        "Rules make policy explicit and auditable; the chain (R1/R2 to R5 to R6) shows inference, not lookup. One "
        "fitted pipeline shared by every model and the search guarantees consistency and no leakage.",
        "Hand-checked forward-chaining cases, an import-time protected-attribute check, leakage tests on fitted "
        "statistics, and a reference comparison with scikit-learn CategoricalNB.",
        f"NB matched the reference to {nb['reference_check']['max_abs_diff_val_proba']:.1e}; validation cost "
        f"{num(nb['all_attributes']['val_expected_cost'])}; five-seed test cost {num(c['naive_bayes'].expected_cost_mean)}.",
        [(f"Why did {L.joined(L.never_fired(F['R']))} never fire on test?", "Their conjunctions are rare in 200 applicants; they remain valid "
          "policy but untested in practice there."),
         ("How are unseen categories handled?", "An all-zero one-hot block, and a sentinel bin that contributes 0 "
          "log-likelihood in Naive Bayes; the agent also abstains on them (G2)."),
         ("Why bins for numerical attributes?", "Training-quantile bins avoid a Gaussian assumption on skewed amounts and "
          "durations; the bin count was tuned on validation.")])

    pages["week5_logistic_regression.md"] = page(
        "Week 5: Logistic regression and thresholds (logistic.py, metrics.py)",
        "Batch gradient descent on cross-entropy plus L2 (bias unpenalised), fixed step 1/L, stop at gradient norm "
        "1e-6; thresholds compared: theoretical 1/6 and the validation-optimal sweep 0.01 to 0.99.",
        "The model is transparent and additive, which also makes the A* heuristic exact. A step of 1/L guarantees a "
        "non-increasing loss without tuning.",
        f"Monotone loss test, gradient check (max relative error {F['gc']['logistic']['w']['max_rel_error']:.1e}), and "
        f"scikit-learn agreement to {lt['max_abs_diff_val_proba']:.1e}.",
        f"lambda = {F['sel']['all_attributes']['config']['lam']:g}, {lt['epochs']} epochs, validation cost "
        f"{num(F['sel']['all_attributes']['val_expected_cost'])} at threshold {F['sel']['all_attributes']['threshold']}; "
        f"1/6 gave {num(F['lr_theory'].expected_cost)} (rejects all).",
        [("Why not use 1/6?", "It assumes calibrated probabilities; the regularised scores were compressed."),
         ("Why was lambda so large?", "Validation cost chose it; the grid was extended so the optimum is interior."),
         ("How would you calibrate?", "Fit Platt scaling or isotonic regression on a held-out calibration set.")])

    pages["week6_perceptron.md"] = page(
        "Week 6: Perceptron and separability (perceptron.py)",
        "Rosenblatt perceptron with labels +/-1, seeded shuffling each epoch and a pocket copy of the best weights; "
        "separability assessed by training errors and a linear-programming feasibility test.",
        "Two independent pieces of evidence avoid presuming the answer; the pocket variant gives usable weights on "
        "non-separable data.",
        "Unit tests on a separable toy problem (converges) and a non-separable one (pocket keeps the best); scipy linprog "
        "cross-check.",
        f"Not separable: best {ps['perceptron_min_end_of_epoch_errors']} of {ps['n_train']} errors in "
        f"{ps['perceptron_max_epochs']:,} epochs, LP infeasible; test cost {num(c['perceptron'].expected_cost_mean)}, the "
        "worst model.",
        [("Why are the errors per epoch so noisy?", "On non-separable data the update rule never settles; every "
          "misclassified row moves the weights."),
         ("How is a threshold set without probabilities?", "By sweeping midpoints of the validation scores for minimum cost."),
         ("What does the LP test check?", "Whether weights exist with y(w.x + b) >= 1 for every row.")])

    pages["week7_mlp_backprop.md"] = page(
        "Week 7: MLP, backpropagation and gradient check (mlp.py, gradcheck.py)",
        "One tanh hidden layer and a sigmoid output; cross-entropy plus L2; hand-derived backpropagation; Xavier "
        "initialisation; hand-written Adam with mini-batches and early stopping on validation loss.",
        "The smallest network that can model interactions; early stopping and L2 limit overfitting on 600 rows.",
        "Central-difference gradient check (eps 1e-5, float64, L2 on); grid over hidden units {4, 8, 16} and lambda "
        "{0, 0.001, 0.01} by validation cost; comparison with all models over five seeds.",
        f"Worst max relative error {gw['max_rel_error']:.2e} (W1; above the 1e-7 aim, below 1e-5), norm-relative "
        f"{gw['norm_rel_error']:.1e}; test cost {num(c['mlp'].expected_cost_mean)} ({num(c['mlp'].expected_cost_std)}), "
        "no better than logistic regression.",
        [("Derive dL/dz2.", "For sigmoid output with cross-entropy, dL/dz2 = (p - y)/n."),
         ("Why tanh?", "Zero-centred and smooth, which suits Xavier initialisation and the gradient check."),
         ("Would you deploy the MLP?", "No: no measurable gain, less transparent, and no admissible A* bound.")])
    return pages


def main():
    R = L.load()
    F = facts(R)
    F["R"] = R
    DOCS.mkdir(exist_ok=True)
    (DOCS / "teachback").mkdir(exist_ok=True)
    (DOCS / "demo_script.md").write_text(demo_script(F))
    (DOCS / "qa_sheet.md").write_text(qa_sheet(F))
    for name, text in teachback(F).items():
        (DOCS / "teachback" / name).write_text(text)
    dry = subprocess.run([sys.executable, "src/credit_assistant/demo.py", "--log", "logs/audit_demo.jsonl"],
                         cwd=L.ROOT, capture_output=True, text=True).stdout
    dry2 = subprocess.run([sys.executable, "src/credit_assistant/demo.py", "--case", "rejection_with_counterfactual",
                           "--edit", "duration=12", "--log", "logs/audit_demo.jsonl"],
                          cwd=L.ROOT, capture_output=True, text=True).stdout
    (DOCS / "demo_dry_run.txt").write_text(dry + "\n# Live edit: apply the counterfactual\n" + dry2)
    print("wrote", sorted(str(p.relative_to(L.ROOT)) for p in DOCS.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
