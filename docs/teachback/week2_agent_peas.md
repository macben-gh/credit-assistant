# Week 2: Agent, PEAS and guardrails (design.py, agent.py)

**What it does.** Specifies the agent with PEAS and a task-environment table, and implements screen(application): perceive (validate), reason (rules, risk score, threshold, counterfactual search), act (APPROVE or REFER-TO-HUMAN, explanation, JSON-lines audit entry).

**Why it was designed this way.** A single loop makes every decision traceable. Guardrails encode the ethics requirements in code, so they cannot be skipped: G1 no automated rejection, G2 abstain on invalid input, G3 protected attributes frozen, G4 uncertainty band.

**How it was verified.** One unit test per guardrail fires it on a crafted input (tests/test_agent.py); a test checks the audit log; the demo runs offline from saved weights.

**Key result.** Seed 42 test: 69 approved, 131 referred (65.5%); 4 abstentions; bad rate among approved 13.0%.

**Likely examiner questions**

- *Why not let the agent reject?* Rejection harms the applicant and the models are uncertain; a human is accountable for every adverse decision.
- *Why is the referral share so high?* Proposed rejections plus 54 uncertainty-band cases; the scores are compressed near the threshold.
- *Is the environment episodic?* Yes: each application is screened independently and does not change the next.
