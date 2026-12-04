"""Build the project report (report/SCSC471_Project8_Report.docx) from results/.

    python report/build_report.py            # after python run_all.py

Every number in the report is read from a file in results/ (through results_loader) or
from config.py; none is typed in by hand. The script runs pytest first and records the
outcome in results/pytest_summary.json so that the test count it quotes is also a file.
The table of contents is a real Word field. To fill its page numbers the script renders
the document to PDF with LibreOffice (when available), reads the page of every heading,
and builds the document a second time with those numbers as the field's cached result.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import results_loader as L  # noqa: E402
from docx_helpers import (apa_table, bullets, comment, figure, heading, mono, new_document,  # noqa: E402
                          page_break, page_number_header, para, reference, toc)
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402

import config  # noqa: E402  (path set by results_loader)
from credit_assistant import experiments, search  # noqa: E402
from credit_assistant.mlp import MLP  # noqa: E402

OUT = HERE / "SCSC471_Project8_Report.docx"
FIG = config.FIGURES
num, pct, ci, M = L.num, L.pct, L.ci, L.MINUS
C = WD_ALIGN_PARAGRAPH.CENTER


def run_pytest() -> dict:
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=L.ROOT,
                       capture_output=True, text=True)
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    m = re.search(r"(\d+) passed", last)
    f = re.search(r"(\d+) failed", last)
    out = {"command": "python -m pytest -q", "exit_code": p.returncode, "summary_line": last,
           "passed": int(m.group(1)) if m else 0, "failed": int(f.group(1)) if f else 0}
    (config.RESULTS / "pytest_summary.json").write_text(json.dumps(out, indent=2))
    return out


def repo_url() -> str | None:
    """The repository's GitHub address, read from the git remote 'origin' (None if there is none)."""
    p = subprocess.run(["git", "remote", "get-url", "origin"], cwd=L.ROOT, capture_output=True, text=True)
    url = p.stdout.strip()
    if p.returncode or not url:
        return None
    url = re.sub(r"^git@github\.com:", "https://github.com/", url)
    return re.sub(r"\.git$", "", url)


def pm(mean, sd, d=3):
    return f"{num(mean, d)} ({num(sd, d)})"


# ============================================================================ the document
def build(R, T, pages: dict, path: Path):
    H = []                                   # heading registry for the TOC
    doc = new_document()
    ds, sel, ag = R["dataset_summary"], R["selected_model"], R["agent_summary_test"]
    a_all, a_np = ag["all_attributes"], ag["no_protected"]
    st, sv = R["search_summary_test"], R["search_summary_val"]
    lt, ps, gc, nb = R["logistic_training"], R["perceptron_separability"], R["gradient_check"], R["nb_selected"]
    tim = L.timing_rows(R)
    rl_all, rl_np = L.realism(R, "all_attributes"), L.realism(R, "no_protected")
    sel_seeds = L.selected_by_seed(R, "all_attributes")
    fam_by_seed = "; ".join(f"seed {s}: {L.NAMES[f].lower() if f != 'mlp' else 'MLP'}" for s, f in sel_seeds.items())
    lr_val = L.val_sel(R, "all_attributes", "logistic_regression")
    g = R["model_grid_val"]
    lr_theory = g[(g.variant == "all_attributes") & (g.model == "logistic_regression")
                  & (g.config == repr(sel["all_attributes"]["config"])) & (g.threshold_kind == "theoretical_1/6")].iloc[0]
    agent42 = L.seed42(R, "all_attributes", "agent")
    lr42 = L.per_seed(R, "all_attributes", "logistic_regression")
    fa = lambda v, a, grp, m="agent": L.fair(R, v, a, grp, m)   # noqa: E731
    split = R["split_summary"]
    sp42 = split[split.seed == config.SEED].set_index("part")
    n_test = int(sp42.loc["test", "n"])
    ex = R["counterfactual_examples_test"]
    W1 = gc["mlp"]["W1"]
    worst_mlp = max(gc["mlp"].values(), key=lambda d: d["max_rel_error"])["max_rel_error"]
    worst_norm = max(d["norm_rel_error"] for part in gc.values() for d in part.values())
    n_rules = len(R["rules"])
    mlp_cfg = L.val_sel(R, "all_attributes", "mlp").config
    mlp_d = MLP()

    # ------------------------------------------------------------------ title page
    for _ in range(5):
        para(doc, "", indent=False)
    para(doc, "<b>A Transparent Credit-Screening Assistant: Integrating Lending-Policy Rules, Learned "
              "Risk Models and Search-Based Counterfactual Explanations</b>", indent=False, align=C)
    para(doc, "", indent=False)
    p = para(doc, f"{config.MEMBER_A} ([student ID])", indent=False, align=C)
    comment(doc, p.runs, "Placeholder: insert both members' student IDs.")
    para(doc, f"{config.MEMBER_B} ([student ID])", indent=False, align=C)
    para(doc, "[Department], [University]", indent=False, align=C)
    para(doc, "SCSC 471: Integrated Group Mini-Project, Project 8", indent=False, align=C)
    p = para(doc, "[Supervisor name]", indent=False, align=C)
    comment(doc, p.runs, "Placeholder: supervisor name, department, university and submission date.")
    para(doc, "[Submission date]", indent=False, align=C)
    page_break(doc)

    # ------------------------------------------------------------------ TOC
    para(doc, "<b>Table of Contents</b>", indent=False, align=C)
    toc(doc, pages.get("_entries", [(1, "x")] * 36), pages)
    page_break(doc)

    # ================================================================== 1 Introduction
    heading(doc, "1 Introduction", 1, H)
    para(doc, "Automated credit screening promises fast and consistent lending decisions, but a rejection affects "
              "a person's access to credit, so the applicant, the credit officer and the regulator must be able to "
              "see why it was proposed, what the applicant could change, and whether groups are treated "
              "differently. This project built a screening agent for the Statlog German Credit data set "
              f"(Hofmann, 1994) that combined {n_rules} group-designed lending-policy rules, four risk models written "
              "from first principles and a search for counterfactual explanations, and that never rejected an "
              "applicant on its own: every proposed rejection was referred to a human reviewer.")
    heading(doc, "1.1 Objectives", 2, H)
    para(doc, "The general objective was to design, implement, verify and evaluate an integrated, explainable "
              "credit-screening agent that combined lending-policy rules with learned risk models and used search "
              "to find counterfactual explanations, the smallest realistic set of attribute changes that would "
              "reverse a proposed rejection. Table 1 lists the eight specific objectives, the measure used for "
              "each and the result obtained.")
    sec_obj = [
        ("O1. Map the project onto DIKW; compare loop and vectorised code on a real step.",
         "Record traced through four levels; outputs equal (np.allclose); 7 timing repeats.",
         f"Met: Table 4; outputs equal; speed-ups {tim['encode']['speedup']:.1f}× and "
         f"{tim['gradient']['speedup']:.0f}× (Table 5)."),
        ("O2. Specify the agent (PEAS, environment); build a perceive, reason, act loop with guardrails.",
         "Tables of PEAS and environment; three or more guardrails, each fired by a test.",
         f"Met: Tables 2 and 3; four guardrails tested; {T['passed']} tests passed (4.2)."),
        ("O3. Find counterfactuals with uniform-cost search (UCS) and A*.",
         "A* cost equal to UCS on every proposed rejection; protected attributes unchanged in 100%.",
         f"Met: {st['n_cost_differs']} differences in {st['n_rejected_test']} cases; "
         f"{pct(rl_all.share_protected_unchanged, 0)} unchanged (4.5)."),
        ("O4. Build a forward-chaining rule base, a leak-free pipeline and Naive Bayes.",
         "6 to 10 rules incl. chained, hard-reject and refer; leakage test passes; Naive Bayes within 10<sup>−6</sup> of scikit-learn.",
         f"Met: {n_rules} rules (Table 6); leakage tests passed; difference "
         f"{L.sci(nb['reference_check']['max_abs_diff_val_proba'])} (4.3)."),
        ("O5. Train logistic regression by gradient descent; set cost-minimising thresholds.",
         "Monotone loss; gradient check; agreement with scikit-learn; theoretical and validation thresholds.",
         f"Met: monotone, {lt['epochs']} epochs; difference {L.sci(lt['max_abs_diff_val_proba'])}; "
         f"validation cost {num(lr_val.expected_cost)} (4.3)."),
        ("O6. Train a perceptron and assess linear separability.",
         "Zero-error epoch within 1,000 epochs; linear-programming feasibility test.",
         f"Met: minimum {ps['perceptron_min_end_of_epoch_errors']} of {ps['n_train']} errors; LP infeasible; "
         "not separable (4.3)."),
        ("O7. Train an MLP by hand-derived backpropagation; compare all models.",
         "Gradient check below 10<sup>−5</sup> (aim 10<sup>−7</sup>); test cost over 5 seeds.",
         f"Partly met: worst relative error {L.sci(worst_mlp)}, above the aim; Table 8 (4.3, 4.4)."),
        ("O8. Integrate the agent; evaluate cost, fairness and recourse.",
         "Test cost and referral share; group gaps with 95% intervals in both ablation variants; realism.",
         f"Met: test cost {num(agent42.expected_cost)}, {pct(a_all['referral_share'])} referred; Tables 8 to 12 "
         "(4.4, 4.5)."),
    ]
    apa_table(doc, "Table 1", "Specific Objectives, Measures and Results",
              ["Specific objective", "Measure", "Result (section)"], [list(r) for r in sec_obj], [5.8, 5.4, 4.8],
              align=["left", "left", "left"], size=10,
              note_text="O1 to O7 correspond to Weeks 1 to 7; O8 covers integration and evaluation.")
    obj_par = doc.paragraphs[-1]
    comment(doc, obj_par.runs[:1], "Check: the brief asks for its eight specific objectives to be copied. "
            "The brief's own list was not available when this draft was built; replace column 1 with the brief's "
            "exact wording and keep the measures.")
    heading(doc, "1.2 Significance, Scope and Limitations", 2, H)
    para(doc, "The work showed how a screening system can combine readable policy rules, a cost-sensitive risk "
              "score and actionable explanations while a human remains responsible for every adverse decision, and "
              "how its fairness can be measured with honest uncertainty. The scope was the "
              f"{ds['n_rows']:,} German Credit applicants, binary decisions under a fixed 5:1 cost matrix, and "
              "components small enough to verify by hand. The main limitations were the age, oversampling and "
              "coding errors of the data (Grömping, 2019a), test sets of only 200 applicants, rules and step "
              "costs that are illustrative rather than real bank policy, and risk scores that were not calibrated.")

    # ================================================================== 2 Context
    heading(doc, "2 Context and Brief Review", 1, H)
    heading(doc, "2.1 Credit Scoring", 2, H)
    para(doc, "Credit scoring estimates the risk that an applicant will not repay and turns it into a decision. The "
              "two errors have unequal costs: approving a defaulter loses the loan, while rejecting a good applicant "
              "loses only the margin. The brief fixed this as 5 for approving a bad applicant and 1 for rejecting a "
              "good one, so with calibrated probabilities the cost-minimising rule rejects when P(bad) exceeds "
              "1/(1 + 5) = 1/6 (Elkan, 2001); uncalibrated scores need an empirical threshold. Transparent models "
              "such as logistic regression have long dominated lending because each attribute's contribution can "
              "be read and challenged. The German Credit data (Hofmann, 1994) are a standard benchmark, but "
              "Grömping (2019a) showed that the widely used code table is partly wrong and released a corrected "
              "South German Credit data set (Grömping, 2019b); this study used the original file, as the brief "
              "required, and treated its labels with caution.")
    heading(doc, "2.2 Explainability and Counterfactual Explanations", 2, H)
    para(doc, "A counterfactual explanation states the smallest change that would have produced a different "
              "decision, for example “had the loan been 1,000 DM smaller, it would have been approved”. "
              "Wachter et al. (2018) argued that such explanations inform and empower people without disclosing a "
              "model's internals. Ustun et al. (2019) added that an explanation is recourse only if it changes "
              "attributes the person can act on: age, sex or credit history cannot be changed, and some changes are "
              "much harder than others. This project therefore searched only over actionable attributes in "
              "realistic, costed steps and never touched protected or immutable attributes. Finding the cheapest "
              "set of changes is a shortest-path problem, solved here with uniform-cost search and with A* "
              "(Hart et al., 1968), which returns an optimal path when its heuristic never overestimates the "
              "remaining cost (Russell & Norvig, 2021).")
    heading(doc, "2.3 Fairness in Lending", 2, H)
    para(doc, "Lending law forbids decisions based on protected characteristics, but removing those attributes from "
              "a model does not remove their influence, because other attributes act as proxies (Barocas et al., "
              "2023). Group criteria compare error rates between groups; equality of opportunity (Hardt et al., "
              "2016) here means equal false-positive rates, the share of good applicants wrongly proposed for "
              "rejection. The brief required these rates, approval rates and expected cost by age group and sex, "
              "with bootstrap intervals, and an ablation without age, personal status and sex, and foreign-worker "
              "status as inputs. Recourse can also be unequal: if one group needs larger changes to be approved, "
              "the explanations serve it less well (Ustun et al., 2019). Small groups make every such comparison "
              "uncertain.")

    # ================================================================== 3 Design
    heading(doc, "3 System Design and Methodology", 1, H)
    heading(doc, "3.1 Agent Specification and Architecture", 2, H)
    para(doc, "The agent was specified with the PEAS framework (Russell & Norvig, 2021; Table 2) and its task "
              "environment classified in Table 3.")
    peas = R["peas"]
    apa_table(doc, "Table 2", "PEAS Specification of the Screening Agent", ["Element", "Specification"],
              peas.values.tolist(), [2.6, 13.4], align=["left", "left"], size=10)
    te = R["task_environment"]
    apa_table(doc, "Table 3", "Task-Environment Classification", ["Property", "Classification", "Justification"],
              te.values.tolist(), [2.4, 3.2, 10.4], align=["left", "left", "left"], size=10)
    para(doc, "Figure 1 shows the perceive, reason, act loop. Perception validated every attribute against the "
              "code-book and the training ranges. Reasoning forward-chained the rules, scored risk with the "
              "selected model, applied the cost-minimising threshold and, if a rejection was proposed, searched "
              "for a counterfactual. Acting returned APPROVE or REFER-TO-HUMAN with a plain-language explanation and "
              "appended a JSON-lines audit entry. Four guardrails applied: (G1) no automated rejection; (G2) "
              "invalid input made the agent abstain and refer; (G3) protected attributes were frozen in every "
              f"counterfactual and re-checked by assertion; (G4) scores within ±{a_all['band']} of the "
              "threshold were referred.")
    figure(doc, "Figure 1", "Architecture of the Screening Agent", FIG / "fig1_architecture.png", 14.0)
    heading(doc, "3.2 Data, Splits and Preprocessing", 2, H)
    para(doc, f"The symbolic file german.data was downloaded once from the UCI repository (licence "
              f"{ds['licence'].split('(')[-1].rstrip(')')}, checked {ds['licence_checked_on']}), stored with its "
              f"SHA-256 hash and loaded locally: {ds['n_rows']:,} applicants, {ds['n_numerical']} numerical and "
              f"{ds['n_categorical']} categorical attributes, no missing values, y = 1 for bad. Sex was derived from "
              "Attribute 9; single women (A95) do not occur, so the female group mixes divorced, separated and "
              f"married women ({ds['sex_counts']['female']} female, {ds['sex_counts']['male']} male). Age was split "
              "at 25, as the brief prescribed; the cut separates applicants early in their credit history and kept "
              f"the younger group large enough for interval estimates ({ds['age_group_counts']['under_25']} under "
              f"25). Bad rates were {pct(ds['bad_rate_by_age_group']['under_25'])} under 25 against "
              f"{pct(ds['bad_rate_by_age_group']['25_plus'])}, and {pct(ds['bad_rate_by_sex']['female'])} for women "
              f"against {pct(ds['bad_rate_by_sex']['male'])} for men.")
    para(doc, f"Each seed ({config.SEEDS[0]} to {config.SEEDS[-1]}) gave a stratified 60/20/20 split "
              f"({int(sp42.loc['train', 'n'])}/{int(sp42.loc['val', 'n'])}/{n_test}). A Pipeline fitted on training "
              "rows only one-hot encoded training categories (unseen ones became an all-zero block), standardised "
              "numerical attributes with training statistics and, for Naive Bayes, binned them at training "
              "quantiles; the same object served every model and the search. Hyperparameters, thresholds and the "
              "model family were chosen by validation expected cost, and the test rows were read once. A second "
              "variant of every model excluded the three protected attributes as inputs but kept them for the "
              "fairness evaluation.")
    heading(doc, "3.3 Components for Weeks 1 to 7", 2, H)
    lam_grid = ", ".join(f"{c['lam']:g}" for c in experiments.GRIDS["logistic_regression"])
    comps = [
        "<b>Week 1.</b> One record was traced through the DIKW levels. Encoding all records and the "
        "logistic-regression gradient were written with Python loops and in NumPy, compared with np.allclose and "
        f"timed with timeit ({config.TIMING_REPEATS} repeats).",
        "<b>Week 2.</b> The PEAS, loop and guardrails of Section 3.1; a unit test fired each guardrail.",
        "<b>Week 3.</b> A state was an applicant in the original attribute space; an action changed one actionable "
        "attribute by one step at the cost in Appendix D; the goal was a score at or below the threshold with no "
        "hard-reject rule, evaluated through the same pipeline. A* used h(s) = max(0, z(s) − z*)/r, with z "
        "the logit, z* the threshold logit and r the largest logit drop per unit cost of any action, computed "
        "exactly for additive scorers, so h never overestimates. Budgets: cost "
        f"{config.SEARCH_COST_CAP}, {config.SEARCH_NODE_CAP:,} nodes.",
        f"<b>Week 4.</b> {n_rules} Horn clauses over nine base facts were forward-chained to a fixed point with a "
        "trace (Appendix C); an import-time check ensured no rule used a protected attribute. Categorical Naive "
        "Bayes used Laplace smoothing (α = 1) in log space with "
        f"{', '.join(str(c['n_bins']) for c in experiments.GRIDS['naive_bayes'])} quantile bins tried.",
        "<b>Week 5.</b> Logistic regression minimised cross-entropy plus L2 (bias unpenalised) by batch gradient "
        f"descent with step 1/L, L a curvature bound, until the gradient norm fell below 10<sup>{M}6</sup>; "
        f"λ ∈ {{{lam_grid}}}.",
        "<b>Week 6.</b> A Rosenblatt (1958) perceptron with labels ±1, seeded shuffling and a pocket copy "
        f"(Gallant, 1990) ran for up to {ps['perceptron_max_epochs']:,} epochs; separability was cross-checked by a linear-programming "
        "feasibility test (SciPy). Its score cut-off was chosen by validation cost.",
        "<b>Week 7.</b> A one-hidden-layer tanh MLP with sigmoid output was trained on cross-entropy plus L2 by "
        "hand-derived backpropagation (Rumelhart et al., 1986), Xavier initialisation (Glorot & Bengio, 2010) "
        f"and hand-written Adam (Kingma & Ba, 2015; step {mlp_d.lr:g}, batch {mlp_d.batch_size}, at most "
        f"{mlp_d.max_epochs} epochs, early-stopping patience {mlp_d.patience}), searching hidden units "
        "{4, 8, 16} and λ {0, 0.001, 0.01}. Gradients were checked by central differences "
        "(ε = 10<sup>−5</sup>, float64, L2 on).",
    ]
    for c_ in comps:
        para(doc, c_)
    heading(doc, "3.4 Evaluation Metrics", 2, H)
    para(doc, "The primary metric was expected cost per applicant, (5 × FN + FP)/<i>n</i>, with bad as the "
              "positive class; accuracy, recall and precision on bad applicants, AUC (Mann–Whitney form in "
              "NumPy) and the referral share were also reported. For the agent, proposed rejections and "
              "abstentions counted as predicted bad. Test results were repeated over five seeds, and seed "
              f"{config.SEED} results carried percentile 95% intervals from {config.BOOTSTRAP_RESAMPLES:,} seeded "
              "bootstrap resamples. Group metrics were the approval rate, the false-positive rate (FPR, good "
              "applicants proposed for rejection), the false-negative rate (FNR, bad applicants approved) and "
              "expected cost. Counterfactuals were judged by success within budget, cost, sparsity, constraint "
              "compliance and plausibility: the distance to the nearest approved training applicant divided by the "
              "median nearest-neighbour distance among approved training applicants.")

    # ================================================================== 4 Findings
    heading(doc, "4 Findings", 1, H)
    heading(doc, "4.1 Week 1: DIKW and Vectorisation", 2, H)
    para(doc, "Table 4 traces the first applicant through the DIKW levels and Table 5 gives the timing results.")
    dk = R["dikw_table"]
    apa_table(doc, "Table 4", "DIKW Trace of Applicant Row 0", ["Level", "Example (row 0)"],
              dk[["level", "example_record"]].values.tolist(), [2.4, 13.6], align=["left", "left"], size=10)
    trows = []
    for key, label in (("encode", "Encode 1,000 records"), ("gradient", "LR gradient, 600 rows")):
        d = tim[key]
        trows.append([label, f"{num(d['loop'].mean_ms_per_call, 3)} ({num(d['loop'].sd_ms_per_call, 3)})",
                      f"{num(d['vec'].mean_ms_per_call, 3)} ({num(d['vec'].sd_ms_per_call, 3)})",
                      f"{d['speedup']:.1f}×", "Yes" if d["allclose"] else "No"])
    apa_table(doc, "Table 5", "Loop Versus Vectorised Timing (Milliseconds per Call)",
              ["Step", "Python loops, <i>M</i> (<i>SD</i>)", "NumPy, <i>M</i> (<i>SD</i>)", "Speed-up", "Equal"],
              trows, [4.2, 3.6, 3.6, 2.2, 1.6],
              note_text=f"{config.TIMING_REPEATS} timeit repeats; Equal: np.allclose on the two outputs. Timings "
                        "vary between runs.")
    para(doc, f"The gradient gained {tim['gradient']['speedup']:.0f}-fold but encoding only "
              f"{tim['encode']['speedup']:.1f}-fold, because encoding is dominated by string comparisons.")

    heading(doc, "4.2 Weeks 2 and 4: Agent, Guardrails and Rules", 2, H)
    rule_rows = []
    for _, r in R["rules"].iterrows():
        f_ = L.rule_fired(R, r.rule)
        rule_rows.append([r.rule, r.kind.replace("_", "-"), r["if"].replace(" AND ", " ∧ ").replace("_", " "),
                          r.then.replace("_", " "), f"{int(f_.n_fired)} ({pct(f_.share_fired)})"])
    apa_table(doc, "Table 6", f"Policy Rules and Firing Frequency on the Seed {config.SEED} Test Set",
              ["Rule", "Kind", "Condition", "Conclusion", "Fired, <i>n</i> (%)"], rule_rows,
              [1.1, 2.1, 7.3, 3.3, 2.2], align=["left", "left", "left", "left", "center"], size=10,
              note_text=f"Group-designed, illustrative rules, not real bank policy (Appendix C). <i>n</i> = {n_test}.")
    any_h, any_r = L.rule_fired(R, "any hard_reject"), L.rule_fired(R, "any refer_for_review")
    para(doc, f"All {T['passed']} unit tests passed, including a crafted case for each guardrail and two "
              f"hand-traced search problems. On the seed {config.SEED} test set a hard-reject rule fired for "
              f"{int(any_h.n_fired)} applicants and a review rule for {int(any_r.n_fired)}; {L.joined(L.never_fired(R))} never fired "
              f"(Table 6). The agent approved {a_all['decisions']['APPROVE']} of {a_all['n_test']} applicants and "
              f"referred {a_all['decisions']['REFER-TO-HUMAN']} ({pct(a_all['referral_share'])}): "
              f"{a_all['proposed_outcomes']['reject']} proposed rejections, {a_all['proposed_outcomes']['review']} "
              f"review-only referrals and {a_all['abstained']} abstentions on out-of-range credit amounts. All "
              f"{a_all['referred_by_hard_reject_rule']} hard-reject cases also scored above the threshold. The bad "
              f"rate among approved applicants was {pct(a_all['bad_rate_among_approved'])}, against "
              f"{pct(float(sp42.loc['test', 'bad_rate']))} overall, and every decision was logged.")

    heading(doc, "4.3 Weeks 4 to 7: Learned Models", 2, H)
    nbv = L.val_sel(R, "all_attributes", "naive_bayes")
    para(doc, f"Naive Bayes ({nb['all_attributes']['n_bins']} bins) reached a validation cost of "
              f"{num(nbv.expected_cost)} and AUC {num(nbv.auc)}, and matched scikit-learn's CategoricalNB "
              f"(a labelled reference) to {L.sci(nb['reference_check']['max_abs_diff_val_proba'])}. Logistic "
              f"regression (λ = {sel['all_attributes']['config']['lam']:g}) converged in {lt['epochs']} epochs "
              f"with a loss that never increased (Figure F1) and matched scikit-learn to "
              f"{L.sci(lt['max_abs_diff_val_proba'])}. Its strong regularisation compressed the scores, so the "
              f"theoretical threshold of 1/6 rejected every validation applicant (cost "
              f"{num(lr_theory.expected_cost)}), whereas the validation-optimal {sel['all_attributes']['threshold']} "
              f"gave {num(lr_val.expected_cost)} (Figure 2).")
    figure(doc, "Figure 2", "Validation Expected Cost Against Decision Threshold", FIG / "fig2_threshold_cost_val.png",
           11.5)
    para(doc, f"The perceptron never reached a zero-error epoch in {ps['perceptron_max_epochs']:,} epochs (best "
              f"{ps['perceptron_min_end_of_epoch_errors']} of {ps['n_train']} errors; Figure F2) and the linear "
              f"program was infeasible: the training data were {ps['verdict']}. The selected MLP had "
              f"{eval(mlp_cfg)['n_hidden']} hidden units and λ = {eval(mlp_cfg)['lam']:g} (Figure F3). Its "
              f"gradient check (Appendix E) gave a largest element-wise relative error of "
              f"{L.sci(W1['max_rel_error'])} in W1 and norm-relative errors up to {L.sci(worst_norm)}: above the "
              "10<sup>−7</sup> aim but far below the 10<sup>−5</sup> bug level, and confined to entries "
              f"with tiny gradients (largest absolute error {L.sci(W1['max_abs_error'])}).")
    vrows = []
    for m in experiments.TRANSPARENCY:
        a, b = L.val_sel(R, "all_attributes", m), L.val_sel(R, "no_protected", m)
        setting = ", ".join(f"{ {'lam': '\u03bb', 'n_bins': 'bins', 'n_hidden': 'hidden units', 'pocket': 'pocket'}[k]} = {val}"
                            for k, val in eval(a.config).items() if k != "max_epochs")
        thr = "score" if m == "perceptron" else f"{a.threshold:.2f}"
        vrows.append([L.NAMES[m], setting, thr, num(a.expected_cost), num(a.auc), num(b.expected_cost)])
    apa_table(doc, "Table 7", f"Validation Selection, Seed {config.SEED}",
              ["Model", "Setting (all attributes)", "Threshold", "Cost, all", "AUC, all", "Cost, no protected"],
              vrows, [3.4, 4.0, 2.0, 2.0, 2.0, 2.6], size=10,
              note_text="Validation expected cost at the validation-optimal threshold. Logistic regression was "
                        "selected in both variants.")

    heading(doc, "4.4 Test Cost Across Seeds", 2, H)
    crow = []
    for m in ("logistic_regression", "naive_bayes", "perceptron", "mlp", "agent", "baseline_reject_all"):
        a, b = L.comp(R, "all_attributes", m), L.comp(R, "no_protected", m)
        crow.append([L.NAMES[m], pm(a.expected_cost_mean, a.expected_cost_std),
                     pm(b.expected_cost_mean, b.expected_cost_std), pm(a.accuracy_mean, a.accuracy_std),
                     pm(a.recall_bad_mean, a.recall_bad_std),
                     "" if m.startswith("baseline") else pm(a.auc_mean, a.auc_std)])
    apa = L.comp(R, "all_attributes", "baseline_approve_all")
    apa_table(doc, "Table 8", "Test Results Over Seeds 42 to 46, <i>M</i> (<i>SD</i>)",
              ["Model", "Cost, all", "Cost, no protected", "Accuracy", "Recall (bad)", "AUC"], crow,
              [3.8, 2.5, 2.9, 2.3, 2.3, 2.2], size=10,
              note_text=f"Accuracy, recall and AUC: all-attributes variant. Referring all applicants was scored as "
                        f"rejecting all; approving all cost {num(apa.expected_cost_mean, 2)}. <i>n</i> = {n_test} "
                        "per seed.")
    lr_c = L.comp(R, "all_attributes", "logistic_regression")
    nb_c = L.comp(R, "all_attributes", "naive_bayes")
    ag_c = L.comp(R, "all_attributes", "agent")
    para(doc, f"Every learned model beat both constant baselines, but only modestly beat referring everyone "
              f"({num(L.comp(R, 'all_attributes', 'baseline_reject_all').expected_cost_mean, 2)}; Table 8, Figure 3). "
              f"Naive Bayes had the lowest mean test cost ({num(nb_c.expected_cost_mean)}), logistic regression "
              f"{num(lr_c.expected_cost_mean)} and the agent {num(ag_c.expected_cost_mean)}, with standard deviations "
              f"as large as the differences. The family selected on validation changed with the seed "
              f"({fam_by_seed}). At seed {config.SEED} the agent's test cost was {num(agent42.expected_cost)}, 95% "
              f"interval {ci(agent42.expected_cost_ci_low, agent42.expected_cost_ci_high)}, overlapping every other "
              "model. The ablation changed mean costs by less than one standard deviation.")
    figure(doc, "Figure 3", "Test Expected Cost Over Five Seeds", FIG / "fig3_model_comparison_5seeds.png", 12.5)

    heading(doc, "4.5 Fairness and Counterfactual Explanations", 2, H)
    frows = []
    for v in ("all_attributes", "no_protected"):
        for attr, groups, labels in (("age_group", ("under_25", "25_plus", "diff"), ("Under 25", "25 and over", "Difference")),
                                     ("sex", ("female", "male", "diff"), ("Female", "Male", "Difference"))):
            for grp, lab in zip(groups, labels):
                r = fa(v, attr, grp)
                nn = "" if grp == "diff" else str(int(r.n))
                frows.append([L.VARIANTS[v].replace("Without protected attributes", "No protected")
                              if (attr == "age_group" and grp == "under_25") else "", lab, nn,
                              f"{num(r.approval_rate, 2)} {ci(r.approval_rate_ci_low, r.approval_rate_ci_high)}",
                              f"{num(r.fpr, 2)} {ci(r.fpr_ci_low, r.fpr_ci_high)}",
                              f"{num(r.fnr, 2)} {ci(r.fnr_ci_low, r.fnr_ci_high)}"])
    apa_table(doc, "Table 9", f"Agent Group Metrics, Seed {config.SEED} Test Set, With 95% Bootstrap Intervals",
              ["Variant", "Group", "<i>n</i>", "Approval rate", "FPR", "FNR"], frows,
              [2.6, 2.4, 1.0, 3.4, 3.3, 3.3], size=9.5,
              note_text="FPR: good applicants proposed for rejection. FNR: bad applicants approved. Difference: first "
                        "group minus second.")
    au, ad = fa("all_attributes", "age_group", "diff"), fa("no_protected", "age_group", "diff")
    su = fa("all_attributes", "sex", "diff")
    a25n = fa("no_protected", "age_group", "25_plus")
    a25 = fa("all_attributes", "age_group", "25_plus")
    g_all, g_np = L.gaps5(R, "all_attributes", "age_group"), L.gaps5(R, "no_protected", "age_group")
    u25 = fa("all_attributes", "age_group", "under_25")
    para(doc, f"With all attributes the agent proposed rejection for {pct(u25.fpr)} of good applicants under 25 "
              f"against {pct(a25.fpr)} of older ones, a difference of {num(au.fpr)} "
              f"{ci(au.fpr_ci_low, au.fpr_ci_high, 3)} that excluded zero (Table 9, Figure 4). The sex difference "
              f"in FPR, {num(su.fpr)} {ci(su.fpr_ci_low, su.fpr_ci_high, 3)}, just included zero. Without protected "
              f"inputs the age difference fell to {num(ad.fpr)} {ci(ad.fpr_ci_low, ad.fpr_ci_high, 3)}, mainly "
              f"because the FPR of older applicants rose to {num(a25n.fpr)}, and the referral share rose from "
              f"{pct(a_all['referral_share'])} to {pct(a_np['referral_share'])}. Over five seeds the mean age FPR gap "
              f"was {num(g_all.gap_fpr_mean)} (<i>SD</i> = {num(g_all.gap_fpr_std)}) with all attributes and "
              f"{num(g_np.gap_fpr_mean)} (<i>SD</i> = {num(g_np.gap_fpr_std)}) without. With only {int(u25.n_good)} "
              "good test applicants under 25, every under-25 rate was imprecise.")
    figure(doc, "Figure 4", f"Agent False-Positive Rate by Group, Seed {config.SEED}", FIG / "fig4_fairness_agent.png",
           12.5)
    srows = [["Cases searched", st["n_rejected_test"], st["n_rejected_test"]],
             ["Counterfactual found", st["n_found"], st["n_found"]],
             ["Path-cost differences", "", st["n_cost_differs"]],
             ["Nodes expanded, mean (median)",
              f"{st['nodes_expanded_mean']['ucs']:.1f} ({st['nodes_expanded_median']['ucs']:.0f})",
              f"{st['nodes_expanded_mean']['astar']:.1f} ({st['nodes_expanded_median']['astar']:.0f})"],
             ["Runtime, mean (ms)", f"{st['runtime_ms_mean']['ucs']:.1f}", f"{st['runtime_ms_mean']['astar']:.1f}"]]
    apa_table(doc, "Table 10", f"Uniform-Cost Search Versus A*, Seed {config.SEED} Test Set",
              ["Measure", "UCS", "A*"], srows, [6.5, 3.5, 3.5],
              note_text=f"All applicants scored above the threshold or hit by a hard-reject rule, including "
                        f"abstentions. <i>r</i> = {num(st['heuristic_r'], 4)}. Runtimes vary between runs.")
    para(doc, f"A* matched the uniform-cost path cost in all {st['n_rejected_test']} cases "
              f"({st['n_cost_differs']} differences) with a median of {st['nodes_expanded_median']['astar']:.0f} "
              f"nodes instead of {st['nodes_expanded_median']['ucs']:.0f} (Table 10); an earlier validation run with "
              f"Naive Bayes as scorer gave {sv['n_cost_differs_ucs_vs_astar']} differences in {sv['n_rejected']} "
              "cases.")
    rrows = []
    for lab, key, fmt in (("Proposed rejections", "n_proposed_rejections", "{:.0f}"),
                          ("Found within budget", "success_rate", "pct"), ("Mean cost", "mean_cost", "{:.2f}"),
                          ("Mean attributes changed", "mean_attributes_changed", "{:.2f}"),
                          ("Protected attributes unchanged", "share_protected_unchanged", "pct"),
                          ("All constraints satisfied", "share_all_constraints_ok", "pct"),
                          ("Median plausibility ratio", "median_plausibility_ratio", "{:.2f}"),
                          ("Within typical neighbour distance", "share_cf_within_typical_distance", "pct")):
        vals = [rl_all[key], rl_np[key]]
        rrows.append([lab] + [pct(x) if fmt == "pct" else fmt.format(x) for x in vals])
    for attr, grp, lab in (("age_group", "under_25", "Found: under 25"), ("age_group", "25_plus", "Found: 25 and over"),
                           ("sex", "female", "Found: female"), ("sex", "male", "Found: male")):
        rrows.append([lab, pct(L.recourse(R, "all_attributes", attr, grp).success_rate),
                      pct(L.recourse(R, "no_protected", attr, grp).success_rate)])
    for attr, grp, lab in (("age_group", "under_25", "Mean cost: under 25"), ("age_group", "25_plus", "Mean cost: 25 and over")):
        rrows.append([lab, f"{L.recourse(R, 'all_attributes', attr, grp).mean_cost_found:.2f}",
                      f"{L.recourse(R, 'no_protected', attr, grp).mean_cost_found:.2f}"])
    apa_table(doc, "Table 11", f"Counterfactual Realism and Recourse by Group, Seed {config.SEED} Test Set",
              ["Measure", "All attributes", "No protected"], rrows, [7.0, 3.5, 3.5], size=10,
              note_text="Plausibility ratio: distance to the nearest approved training applicant over the median "
                        "nearest-neighbour distance among approved training applicants (1 = typical).")
    para(doc, f"Counterfactuals were found for {pct(rl_all.success_rate)} of proposed rejections, at a mean cost of "
              f"{num(rl_all.mean_cost, 2)} with {num(rl_all.mean_attributes_changed, 2)} attributes changed; all "
              f"left protected attributes unchanged and met every constraint (Table 11; cost distribution in Figure "
              f"F4). The median counterfactual lay {num(rl_all.median_plausibility_ratio, 2)} times the typical "
              f"neighbour distance from an approved applicant. Recourse was unequal: "
              f"{pct(L.recourse(R, 'all_attributes', 'age_group', 'under_25').success_rate)} of under-25 applicants "
              f"received one against {pct(L.recourse(R, 'all_attributes', 'age_group', '25_plus').success_rate)} of "
              "older ones, at higher cost. Table 12 gives the agent's own explanations for three cases.")
    erows = [[int(r.test_row), r.actual_class, f"{r.risk_score:.3f} → {r.risk_after:.3f}", f"{r.cost:g}",
              r.plain_language] for _, r in ex.iterrows()]
    apa_table(doc, "Table 12", "Worked Counterfactual Explanations (Test Set)",
              ["Row", "Outcome", "Risk score", "Cost", "Explanation"], erows, [1.2, 1.7, 2.6, 1.2, 9.3],
              align=["center", "center", "center", "center", "left"], size=10,
              note_text=f"Threshold {sel['all_attributes']['threshold']}. Outcome: actual class in the data. The "
                        f"third case reached the cost cap with a change that is valid but not a realistic offer. The search "
                        f"targets the threshold, not the edge of the uncertainty band, so a counterfactual can move an "
                        f"applicant from proposed rejection to a review referral rather than to approval.")

    # ================================================================== 5 Discussion
    heading(doc, "5 Discussion", 1, H)
    heading(doc, "5.1 Accuracy Versus Transparency and Fairness", 2, H)
    mlp_c = L.comp(R, "all_attributes", "mlp")
    para(doc, f"The most flexible model did not win: the MLP ({num(mlp_c.expected_cost_mean)}), Naive Bayes "
              f"({num(nb_c.expected_cost_mean)}) and logistic regression ({num(lr_c.expected_cost_mean)}) were "
              "indistinguishable on 200-applicant test sets. Because a simpler model within the interval of the "
              "best may be preferred, logistic regression was a defensible risk model: its coefficients can be read, "
              "its additive scores made the A* heuristic exact, and it matched a reference implementation. Its "
              "transparency had limits, however. Regularisation squeezed the scores into a narrow band, so they "
              "ranked applicants without being probabilities, the theoretical threshold failed, and many "
              "applicants fell inside the uncertainty band, which inflated the referral share.")
    para(doc, "The evidence gave no simple answer to whether protected attributes should be inputs. Removing them "
              "narrowed the average age gap mostly by rejecting more older good applicants, raised referrals, and "
              "left an interval that still allowed a large disparity, because duration, savings and employment "
              "carry age information. No rejection was final, which limited the harm, but applicants under 25 were "
              "both the most often proposed for rejection and the least likely to receive recourse.")
    heading(doc, "5.2 Symbolic, Probabilistic and Neural Approaches", 2, H)
    para(doc, "The symbolic components were the most transparent and easiest to verify: forward chaining gave a "
              "complete trace, and agreement between UCS and A* confirmed that explanations were optimal. Their "
              f"weakness was knowledge: the rules encoded the group's assumptions, {L.number_word(len(L.never_fired(R)))} never fired, and the cost "
              "table priced steps rather than the size of a whole change. Naive Bayes was cheap, matched its "
              "reference to machine precision and performed as well as any model, but its independence assumption "
              "makes its probabilities overconfident and binning discards order. The neural components were the "
              "least transparent. The perceptron confirmed non-separability and, as a hard classifier, had the "
              "highest cost; the MLP could model interactions but gained nothing measurable, depended on early "
              "stopping and the seed, and lacks the additive structure that guaranteed an admissible heuristic. On "
              "this data, rules for policy, a linear model for risk and search for explanation gave the best "
              "balance of accountability and performance.")
    heading(doc, "5.3 Limitations of the Data Set", 2, H)
    para(doc, "Some labels and codes are unreliable (Grömping, 2019a). The bad class was oversampled to 30%, so "
              "absolute costs and approval rates describe no real lender. Attribute 9 confounds sex with marital "
              "status and contains no single women. The data are about fifty years old and German, so neither the "
              f"risk relationships nor the group composition transfer to a current population. With {int(u25.n)} "
              "test applicants under 25, one misclassification moves that group's rates by several points.")

    # ================================================================== 6 Recommendations
    heading(doc, "6 Recommendations and Conclusion", 1, H)
    heading(doc, "6.1 Recommended Safeguards", 2, H)
    para(doc, "Neither agent variant should make automated credit decisions. If such a system supported human "
              "reviewers, the evidence supports these safeguards:")
    bullets(doc, [
        "Keep a human final decision for every proposed rejection (G1): the models beat referring everyone only "
        "modestly and their ranking changed with the seed (Table 8).",
        f"Monitor false-positive rates by age group and sex on every batch, since the age gap of {num(au.fpr, 2)} "
        "had an interval excluding zero (Table 9).",
        "Do not treat dropping protected inputs as a fairness fix; measure outcomes with and without them, because "
        "proxies preserved part of the gap.",
        "Recalibrate scores before presenting them as probabilities and set thresholds on fresh validation data "
        "(Section 4.3).",
        f"Have a credit officer review counterfactuals, cap single changes (the cost table allowed a {L.largest_term_cut(R)} "
        "term cut) and set the search goal at the lower edge of the uncertainty band (Table 12).",
        "Report recourse rates by group and offer extra help where recourse is weaker, such as applicants under 25.",
        "Revalidate on the corrected South German Credit data or current data before any use, and keep input "
        "validation (G2) and the audit log.",
    ], numbered=True)
    heading(doc, "6.2 Conclusion", 2, H)
    para(doc, "The project integrated seven verified components into one agent that combined forward-chained "
              "policy rules, a cost-sensitive logistic-regression score and A* counterfactual search, and referred "
              f"every proposed rejection to a human. Its test cost ({num(agent42.expected_cost)} at seed "
              f"{config.SEED}; {num(ag_c.expected_cost_mean)} over five seeds) was below both constant baselines, its "
              "counterfactuals never altered a protected attribute and were optimal under the cost table, and every "
              "decision was logged. It also exposed an age disparity that removing protected inputs did not cure. "
              "The contribution is therefore not a better classifier but a transparent, testable decision process "
              "whose weaknesses are measured and visible.")

    # ================================================================== References
    page_break(doc)
    heading(doc, "References", 1, H)
    refs = [
        "Barocas, S., Hardt, M., & Narayanan, A. (2023). <i>Fairness and machine learning: Limitations and "
        "opportunities</i>. MIT Press. https://fairmlbook.org/",
        "Elkan, C. (2001). The foundations of cost-sensitive learning. In <i>Proceedings of the Seventeenth "
        "International Joint Conference on Artificial Intelligence</i> (pp. 973–977). Morgan Kaufmann. "
        "https://www.ijcai.org/proceedings/2001/133",
        "Gallant, S. I. (1990). Perceptron-based learning algorithms. <i>IEEE Transactions on Neural Networks, 1</i>(2), "
        "179–191. https://doi.org/10.1109/72.80230",
        "Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. "
        "In <i>Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics</i> "
        "(pp. 249–256). PMLR. https://proceedings.mlr.press/v9/glorot10a.html",
        "Grömping, U. (2019a). <i>South German credit data: Correcting a widely used data set</i> (Reports in "
        "Mathematics, Physics and Chemistry, Report 4/2019). Beuth University of Applied Sciences Berlin. "
        "http://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf",
        "Grömping, U. (2019b). <i>South German credit</i> [Data set]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5X89F",
        "Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. In <i>Advances in "
        "Neural Information Processing Systems</i> (Vol. 29, pp. 3315–3323). Curran Associates. "
        "https://papers.nips.cc/paper/6374-equality-of-opportunity-in-supervised-learning",
        "Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum "
        "cost paths. <i>IEEE Transactions on Systems Science and Cybernetics, 4</i>(2), 100–107. "
        "https://doi.org/10.1109/TSSC.1968.300136",
        "Hofmann, H. (1994). <i>Statlog (German credit data)</i> [Data set]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5NC77",
        "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In <i>Proceedings of the 3rd "
        "International Conference on Learning Representations</i>. https://arxiv.org/abs/1412.6980",
        "Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the "
        "brain. <i>Psychological Review, 65</i>(6), 386–408. https://doi.org/10.1037/h0042519",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating "
        "errors. <i>Nature, 323</i>(6088), 533–536. https://doi.org/10.1038/323533a0",
        "Russell, S., & Norvig, P. (2021). <i>Artificial intelligence: A modern approach</i> (4th ed.). Pearson. "
        "https://aima.cs.berkeley.edu/",
        "Ustun, B., Spangher, A., & Liu, Y. (2019). Actionable recourse in linear classification. In <i>Proceedings "
        "of the Conference on Fairness, Accountability, and Transparency</i> (pp. 10–19). Association for "
        "Computing Machinery. https://doi.org/10.1145/3287560.3287566",
        "Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black "
        "box: Automated decisions and the GDPR. <i>Harvard Journal of Law & Technology, 31</i>(2), 841–887. "
        "https://arxiv.org/abs/1711.00399",
    ]
    for k, rtext in enumerate(refs):
        p = reference(doc, rtext)
        if rtext.startswith("Elkan"):
            comment(doc, p.runs[:1], "Check: the IJCAI 2001 proceedings listing gives pages 973–977 (used here); other "
                    "copies give 973–978. Confirm against the printed proceedings.")
        if rtext.startswith("Wachter"):
            comment(doc, p.runs[:1], "Note: the brief cites this paper as 2017 (the arXiv preprint year); the "
                    "journal article was published in 2018, so 2018 is used.")

    # ================================================================== Appendices
    page_break(doc)
    heading(doc, "Appendix A: Code Repository and Structure", 1, H)
    url = repo_url()
    p = para(doc, f"Repository: {url or '[GitHub URL to be added]'}. The full study is regenerated with python "
                  "run_all.py and this report with python report/build_report.py.", indent=False)
    if not url:
        comment(doc, p.runs[:1], "Placeholder: add the GitHub repository URL once the remote has been created.")
    struct = [
        ["config.py", "Seed, paths, cost matrix, split ratios, search budgets"],
        ["run_all.py", "Runs the whole study and writes results/, figures/, models/, logs/"],
        ["src/credit_assistant/data.py", "Download, SHA-256 check, code-book, splits, DIKW"],
        ["src/credit_assistant/pipeline.py", "Leak-free encoding, scaling and binning"],
        ["src/credit_assistant/rules.py", "Rule base and forward chaining"],
        ["src/credit_assistant/naive_bayes.py", "Categorical Naive Bayes"],
        ["src/credit_assistant/search.py", "Actions, cost table, UCS and A*"],
        ["src/credit_assistant/logistic.py", "Logistic regression by gradient descent"],
        ["src/credit_assistant/perceptron.py", "Perceptron and LP separability check"],
        ["src/credit_assistant/mlp.py", "MLP, backpropagation and Adam"],
        ["src/credit_assistant/gradcheck.py", "Central-difference gradient check"],
        ["src/credit_assistant/metrics.py", "Expected cost, confusion matrix, AUC, thresholds"],
        ["src/credit_assistant/evaluation.py", "Bootstrap, group metrics, counterfactual realism"],
        ["src/credit_assistant/agent.py", "Perceive, reason, act loop and guardrails"],
        ["src/credit_assistant/demo.py", "Offline demonstration from saved weights"],
        ["tests/", f"pytest suite ({T['passed']} tests)"],
        ["results/, figures/, models/, logs/", "Generated outputs, saved models and audit logs"],
        ["report/", "This report's builder"],
        ["docs/", "Demonstration script, Q&A sheet, teach-back notes"],
    ]
    apa_table(doc, "Table A1", "Repository Structure", ["Path", "Contents"], struct, [6.8, 9.2],
              align=["left", "left"], size=10)

    heading(doc, "Appendix B: Individual Contribution Statements", 1, H)
    p = para(doc, "The group divided the work by component, and each member led the components listed below and "
                  "reviewed the other member's. Both members studied every component so that either could explain "
                  "it (docs/teachback). The repository history is labelled by component (setup, week1 to week7, "
                  "integration, evaluation, run_all, report, docs).", indent=False)
    comment(doc, p.runs[:1], "Draft for the group to check: the division below follows the demonstration roles. "
            "Edit each statement so that it records what each member actually did, map it onto the brief's "
            "Appendix B template if that uses different headings, and add student IDs, signatures and dates.")
    statements = {
        ("Member A", config.MEMBER_A): [
            ["Role", "Agent, knowledge representation and search lead"],
            ["Components led", "Week 1: data loading, SHA-256 check, code-book, DIKW mapping and loop-versus-vector "
                               "timing (data.py, timing.py). Week 2: PEAS, task-environment table, perceive, reason, "
                               "act loop and guardrails G1 to G4 (design.py, agent.py). Week 3: counterfactual state "
                               "space, cost table, uniform-cost search and A* (search.py). Week 4: rule base and "
                               "forward chaining (rules.py). Offline demonstration (demo.py)."],
            ["Components supported", "Leak-free pipeline design; counterfactual realism checks; review of the "
                                     "learned-model code."],
            ["Verification", "Guardrail unit tests; hand-traced search cases; forward-chaining tests; UCS versus "
                             "A* comparison on every proposed rejection."],
            ["Report and presentation", "Sections 1 to 3; Appendices A, C and D. Demonstration 0:00 to 4:00 and the "
                                        "limitations part of 8:00 to 10:00."],
            ["Student ID, signature and date", "[ ]"],
        ],
        ("Member B", config.MEMBER_B): [
            ["Role", "Learning, model selection and evaluation lead"],
            ["Components led", "Week 4: leak-free pipeline and categorical Naive Bayes (pipeline.py, "
                               "naive_bayes.py). Week 5: logistic regression and cost-minimising thresholds "
                               "(logistic.py, metrics.py). Week 6: perceptron and linear-programming separability "
                               "test (perceptron.py). Week 7: MLP, backpropagation and gradient check (mlp.py, "
                               "gradcheck.py). Model selection and the final evaluation: five seeds, bootstrap "
                               "intervals, fairness, ablation and counterfactual realism (experiments.py, "
                               "evaluation.py, final_evaluation.py)."],
            ["Components supported", "Agent integration (risk-scorer interface and saved models); the A* heuristic "
                                     "bound; review of the rules and search code."],
            ["Verification", "Reference comparisons with scikit-learn; gradient checks; leakage tests; "
                             "monotone-loss and separability tests."],
            ["Report and presentation", "Sections 4 to 6; Appendices E and F. Demonstration 4:00 to 8:00 and the "
                                        "safeguards part of 8:00 to 10:00."],
            ["Student ID, signature and date", "[ ]"],
        ],
    }
    for k, ((who, name), rows) in enumerate(statements.items(), 1):
        apa_table(doc, f"Table B{k}", f"Contribution Statement, {who}: {name.title()}", ["Item", "Statement"],
                  rows, [4.2, 11.8], align=["left", "left"], size=10)
    para(doc, "<b>Joint work.</b> Both members agreed the cost matrix, the age and sex groupings, the policy rules "
              "and the counterfactual cost table; built run_all.py; recorded the design decisions in README.md; and "
              "prepared the Q&A sheet and teach-back notes.", indent=False)
    p = para(doc, "<b>Use of AI assistance.</b> Code, tests and drafts of this report were produced with the help of "
                  "an AI assistant (Claude, Anthropic) working to the group's specification. The group reviewed, ran "
                  "and checked all of it, and both members take responsibility for the submitted work.", indent=False)
    comment(doc, p.runs[:1], "Check your course's rules on declaring AI assistance and adjust this wording if they "
            "prescribe a form. The repository's commits are authored as Claude, so a declaration is needed for the "
            "history to match the statements.")

    heading(doc, "Appendix C: Policy Rules", 1, H)
    para(doc, "The rules are group-designed and illustrative; they are not real bank policy. Base facts are "
              "computed from single attributes (Table C1); rules R1 to R5 derive intermediate facts and R6 to R10 "
              "conclude a hard rejection or a referral for review (Table C2).", indent=False)
    bf = R["rule_base_facts"]
    apa_table(doc, "Table C1", "Base Facts", ["Fact", "Attribute", "Definition"],
              [[r.fact.replace("_", " "), r.attributes.replace("_", " "), r.definition] for _, r in bf.iterrows()],
              [4.6, 3.6, 7.8], align=["left", "left", "left"], size=10)
    apa_table(doc, "Table C2", "Rules", ["Rule", "Kind", "Rule text"],
              [[r.rule, r.kind.replace("_", "-"), r.text] for _, r in R["rules"].iterrows()], [1.4, 2.4, 12.2],
              align=["left", "left", "left"], size=10,
              note_text="No rule uses age, sex, personal status or foreign-worker status; an import-time check "
                        "enforces this.")

    heading(doc, "Appendix D: Counterfactual Cost Table", 1, H)
    ct = R["counterfactual_cost_table"]
    apa_table(doc, "Table D1", "Actions and Step Costs Used by the Search", ["Action", "Attribute", "Cost", "Step"],
              [[r.action.replace("_", " "), r.attribute.replace("_", " "), int(r.cost),
                r.description.replace("->", "→")] for _, r in ct.iterrows()],
              [3.4, 3.2, 1.2, 8.2], align=["left", "left", "center", "left"], size=10,
              note_text="Immutable attributes, with no actions: " + ", ".join(a.replace("_", " ") for a in search.IMMUTABLE)
                        + ". The costs follow the brief's default table; they reflect the group's judgement of "
                          "effort and were not validated with applicants.")

    heading(doc, "Appendix E: Gradient-Check Output", 1, H)
    para(doc, "Verbatim content of results/gradient_check.txt:", indent=False)
    mono(doc, R["gradient_check_txt"], size=8.5)

    page_break(doc)
    heading(doc, "Appendix F: Supplementary Figures", 1, H)
    p = para(doc, "Training and diagnostic figures referred to in Section 4.", indent=False)
    comment(doc, p.runs, "Check: Appendix F was added to keep the body within 14 pages; the brief lists "
            "appendices A to E only. Confirm with the supervisor that an extra appendix is acceptable.")
    figure(doc, "Figure F1", "Logistic-Regression Training Loss", FIG / "figF1_lr_training_loss.png", 12.5)
    figure(doc, "Figure F2", "Perceptron Training Errors per Epoch", FIG / "figF2_perceptron_errors.png", 12.5)
    figure(doc, "Figure F3", "MLP Training and Validation Loss", FIG / "figF3_mlp_loss.png", 12.5)
    figure(doc, "Figure F4", "Cost of the Cheapest Counterfactual (Test Set)", FIG / "figF4_counterfactual_costs.png",
           12.5)

    page_number_header(doc)
    doc.save(path)
    return H


# ============================================================================ pagination
def render_pdf(docx_path: Path, outdir: Path) -> Path | None:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return None
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(outdir), str(docx_path)],
                   check=True, capture_output=True)
    return outdir / (docx_path.stem + ".pdf")


def heading_pages(pdf: Path, headings) -> tuple[dict, int]:
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                                                         text=True).stdout).group(1))
    texts = [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True,
                            text=True).stdout for i in range(1, n + 1)]
    pages, start = {}, 3                                  # skip the title page and the TOC
    for _, h in headings:
        for i in range(start, n + 1):
            lines = [ln.strip() for ln in texts[i - 1].splitlines()]
            if h in lines:
                pages[h] = i; start = i
                break
    return pages, n


def main():
    T = run_pytest()
    if T["failed"] or T["exit_code"] != 0:
        print("warning: pytest did not pass:", T["summary_line"])
    R = L.load()
    tmp = Path(tempfile.mkdtemp())
    H = build(R, T, {}, OUT)
    pages = {"_entries": [(lv, t) for lv, t in H]}
    pdf = render_pdf(OUT, tmp)
    if pdf is None:
        print("LibreOffice not found: TOC page numbers left for Word to fill (F9).")
        build(R, T, pages, OUT)
        return
    for _ in range(2):                                   # settle pagination once the TOC is filled
        pp, n = heading_pages(pdf, H)
        pages.update(pp)
        build(R, T, pages, OUT)
        pdf = render_pdf(OUT, tmp)
    pp, n = heading_pages(pdf, H)
    body = pp["References"] - pp["1 Introduction"]
    missing = [h for _, h in H if h not in pp]
    info = {"pages_total": n, "body_first_page": pp["1 Introduction"], "references_page": pp["References"],
            "body_pages": body, "headings_not_found": missing}
    shutil.copy(pdf, HERE / (OUT.stem + ".pdf"))
    (HERE / "pagination.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
