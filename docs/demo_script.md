# Demonstration script (10 minutes)

Project 8: A Transparent Credit-Screening Assistant.
Member A: ONWUEKWE STEPHEN CHIMANKPA. Member B: OKOH CHARLES CHIBUIKE.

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

1. **Clear approval.** Point at: risk score below the threshold 0.3,
   no rules fired, APPROVE, audit id.
2. **Borderline case.** Point at: score just under the threshold, so guardrail G4 (the +/-0.01 band)
   refers it. "The agent is not sure, so a human decides."
3. **Rejection with counterfactual.** Point at: proposed rejection, REFER-TO-HUMAN (guardrail G1), the
   counterfactual ("changing the duration ... would change the decision"), and that age, sex and
   foreign-worker status were never changed (G3).

Live edit (about 40 seconds): apply the counterfactual. The proposed rejection disappears, but the new
score lands just under the threshold, inside the +/-0.01 band, so the agent still refers the case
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
- Test cost over seeds 42 to 46, mean (SD): logistic regression 0.590
  (0.036), Naive Bayes 0.565
  (0.051), perceptron 0.662
  (0.036), MLP 0.576
  (0.063), agent 0.598
  (0.056). Refer-everyone baseline 0.70.
- Message: "The models are statistically indistinguishable; the selected family changed with the seed.
  We kept logistic regression at seed 42 because it was best on validation and is the most transparent."
- Why the 1/6 threshold failed: regularised scores were squeezed, so 1/6 rejected everyone on validation
  (cost 0.700); the validation-optimal threshold gave
  0.355.

Open `results/gradient_check.txt`:
- Central differences, eps = 1e-5, float64, L2 on. Worst element-wise relative error 2.418e-07 (W1),
  norm-relative errors about 1e-10 or smaller. "Above the 1e-7 aim but far below the 1e-5 bug level; the
  worst entries have tiny gradients, so rounding dominates the ratio."
- Perceptron: never reached zero errors in 1,000 epochs and the LP was infeasible:
  not linearly separable.

## 6:00 to 8:00 Fairness, counterfactual realism and ablation (Member B)

Show Figure 4 (Table 9).
- With all attributes, good applicants under 25 were proposed for rejection at 63.6% vs
  30.5% for 25 and over: difference 0.331 [0.122, 0.554],
  excluding zero.
- Sex FPR difference 0.175 [−0.003, 0.352]: just includes zero.
- Ablation (no age, sex/status or foreign worker as inputs): age difference 0.086
  [−0.125, 0.305], but mainly because the 25-and-over FPR rose to
  0.551; referrals rose from 65.5% to 80.5%.
  Five-seed mean age FPR gap 0.242 vs 0.156.
- Small groups: only 38 test applicants under 25, so intervals are wide.

Counterfactual realism (Table 11):
- Found for 93.5% of proposed rejections; mean cost 5.03;
  1.80 attributes changed; protected unchanged 100%;
  all constraints met 100%.
- A* vs UCS: 0 cost differences in 95 cases, median nodes
  9 vs 40.
- Unequal recourse: found for 84.6% of under-25 vs 97.0% of older applicants.

## 8:00 to 10:00 Limitations and safeguards (both)

**Member A, limitations (about 50 seconds)**
- 1970s German data, bad class oversampled to 30%, known coding errors (Groemping, 2019); Attribute 9 mixes
  sex with marital status and has no single women.
- 200 test applicants per seed: wide intervals, and the model ranking changed with the seed.
- Rules and step costs are group-designed and illustrative; one counterfactual asked for a 60 to 6 month term cut.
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
