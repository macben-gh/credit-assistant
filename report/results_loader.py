"""Read every result the report and the presentation notes quote, straight from results/.

Nothing in this module computes a new statistic from raw data: it only loads the files
that run_all.py wrote and formats their values. The report and the notes therefore
cannot quote a number that the submitted code did not produce.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import config  # noqa: E402

RES = config.RESULTS
MINUS = "−"


def _json(name):
    return json.loads((RES / name).read_text())


def _csv(name):
    return pd.read_csv(RES / name)


def load() -> dict:
    R = {k: _json(f"{k}.json") for k in (
        "dataset_summary", "selected_model", "agent_summary_test", "search_summary_test", "search_summary_val",
        "timing", "logistic_training", "perceptron_separability", "gradient_check", "nb_selected")}
    for k in ("split_summary", "timing", "model_selection_val", "model_grid_val", "model_comparison_5seeds",
              "test_metrics_per_seed", "test_metrics_seed42_ci", "fairness_seed42_ci", "fairness_gaps_5seeds",
              "counterfactual_realism_test", "counterfactual_by_group_test", "counterfactual_examples_test",
              "peas", "task_environment", "dikw_table", "rules", "rule_base_facts", "counterfactual_cost_table",
              "rule_firing_test", "search_ucs_vs_astar_test"):
        R[k + "_csv" if k == "timing" else k] = _csv(f"{k}.csv")
    R["gradient_check_txt"] = (RES / "gradient_check.txt").read_text()
    return R


# ---------------------------------------------------------------------------- formatting
def num(x, d=3) -> str:
    s = f"{x:.{d}f}"
    return s.replace("-", MINUS) if s.startswith("-") else s


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}%"


def ci(lo, hi, d=2) -> str:
    return f"[{num(lo, d)}, {num(hi, d)}]"


def sci(x, d=1) -> str:
    m, e = f"{x:.{d}e}".split("e")
    return f"{m} × 10<sup>{int(e)}</sup>".replace("<sup>-", "<sup>" + MINUS)


NAMES = {"logistic_regression": "Logistic regression", "naive_bayes": "Naive Bayes", "perceptron": "Perceptron",
         "mlp": "MLP", "agent": "Integrated agent", "baseline_reject_all": "Baseline: refer all",
         "baseline_approve_all": "Baseline: approve all"}
VARIANTS = {"all_attributes": "All attributes", "no_protected": "Without protected attributes"}


# ---------------------------------------------------------------------------- lookups
def fair(R, variant, attr, group, model="agent"):
    f = R["fairness_seed42_ci"]
    if group == "diff":
        row = f[(f.variant == variant) & (f.model == model) & (f.attribute == attr) & f.group.str.startswith("difference")]
    else:
        row = f[(f.variant == variant) & (f.model == model) & (f.attribute == attr) & (f.group == group)]
    return row.iloc[0]


def comp(R, variant, model):
    c = R["model_comparison_5seeds"]
    return c[(c.variant == variant) & (c.model == model)].iloc[0]


def seed42(R, variant, model):
    t = R["test_metrics_seed42_ci"]
    return t[(t.variant == variant) & (t.model == model)].iloc[0]


def per_seed(R, variant, model, seed=config.SEED):
    t = R["test_metrics_per_seed"]
    return t[(t.variant == variant) & (t.model == model) & (t.seed == seed)].iloc[0]


def selected_by_seed(R, variant):
    t = R["test_metrics_per_seed"]
    return t[t.variant == variant].groupby("seed").selected_family.first().to_dict()


def val_sel(R, variant, model):
    v = R["model_selection_val"]
    return v[(v.variant == variant) & (v.model == model)].iloc[0]


def realism(R, variant):
    r = R["counterfactual_realism_test"]
    return r[r.variant == variant].iloc[0]


def recourse(R, variant, attr, group):
    r = R["counterfactual_by_group_test"]
    return r[(r.variant == variant) & (r.attribute == attr) & (r.group == group)].iloc[0]


def gaps5(R, variant, attr, model="agent"):
    g = R["fairness_gaps_5seeds"]
    return g[(g.variant == variant) & (g.model == model) & (g.attribute == attr)].iloc[0]


def timing_rows(R):
    t = R["timing_csv"]
    out = {}
    for step, key in (("encode", "encode"), ("logistic", "gradient")):
        sub = t[t.step.str.startswith(step)]
        loop = sub[sub.implementation.str.contains("loops")].iloc[0]
        vec = sub[sub.implementation.str.contains("vectorised")].iloc[0]
        out[key] = {"loop": loop, "vec": vec, "speedup": R["timing"][key]["speedup_mean"],
                    "allclose": R["timing"][key]["allclose"], "maxdiff": R["timing"][key]["max_abs_diff"]}
    return out


def rule_fired(R, rule):
    f = R["rule_firing_test"]
    return f[f.rule == rule].iloc[0]


def never_fired(R) -> list[str]:
    f = R["rule_firing_test"]
    return [r for r in R["rules"].rule if int(f[f.rule == r].n_fired.iloc[0]) == 0]


def joined(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def number_word(n: int) -> str:
    return {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(n, str(n))


def largest_term_cut(R) -> str:
    """The largest term reduction among the worked examples, e.g. '60 to 6 month'."""
    import re
    best = None
    for t in R["counterfactual_examples_test"].plain_language:
        m = re.search(r"term from (\d+) to (\d+) months", t)
        if m and (best is None or int(m.group(1)) - int(m.group(2)) > best[0] - best[1]):
            best = (int(m.group(1)), int(m.group(2)))
    return f"{best[0]} to {best[1]} month"
