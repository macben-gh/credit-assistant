"""Week 2: PEAS specification and task-environment classification, as data.

Kept as code so run_all.py writes the same tables the report uses.
"""
import pandas as pd

PEAS = [
    ("Performance",
     "Expected misclassification cost per applicant (5 for approving a bad applicant, 1 for rejecting a good one); "
     "accuracy; recall on bad applicants; group-level gaps in false-positive and false-negative rates by age group and sex; "
     "counterfactual validity (success within budget) and cost; share of decisions referred to a human."),
    ("Environment",
     "A stream of loan applications (German Credit schema); the group-designed lending policy; "
     "the human credit officer who receives every proposed rejection."),
    ("Actuators",
     "Decision output (APPROVE, or REFER-TO-HUMAN carrying a proposed rejection); plain-language explanation "
     "with fired rules, risk score and counterfactual; JSON-lines audit-log entry."),
    ("Sensors",
     "The application record (20 attributes) and its schema validation against the code-book and the training ranges."),
]

TASK_ENVIRONMENT = [
    ("Observable", "Partially observable",
     "The record omits much that drives repayment (income, other debts, future shocks), so the true risk state is hidden."),
    ("Deterministic", "Stochastic",
     "The same profile can end in repayment or default; outcomes are uncertain given what the agent sees."),
    ("Episodic", "Episodic",
     "Each application is screened independently; one decision does not change the next applicant's record."),
    ("Static", "Static",
     "The application does not change while the agent deliberates (policy or population drift is out of scope)."),
    ("Discrete", "Discrete",
     "A finite action set (APPROVE / REFER) and, for the search, discrete attribute steps; amount and duration are integers."),
    ("Agents", "Single-agent",
     "Only the screening agent acts; the human reviewer is part of the environment, and applicants do not act strategically here."),
    ("Known", "Known",
     "The agent's designers know the rules of its world: the cost matrix, the policy and the effect of each action are specified."),
]


def peas_table() -> pd.DataFrame:
    return pd.DataFrame(PEAS, columns=["element", "specification"])


def task_environment_table() -> pd.DataFrame:
    return pd.DataFrame(TASK_ENVIRONMENT, columns=["property", "classification", "justification"])
