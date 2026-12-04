"""Regenerate every result, table and figure from scratch: python run_all.py

Stages are added phase by phase. Raw data are downloaded only if data/raw/ is
empty; every later stage loads the local, hash-verified copy.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402

import config  # noqa: E402
import pandas as pd  # noqa: E402

from credit_assistant import data, design, metrics, rules, search, timing  # noqa: E402
from credit_assistant.naive_bayes import fit_naive_bayes  # noqa: E402


def stage_data() -> "data.pd.DataFrame":
    data.download_raw()
    df = data.load_dataset()
    data.codebook_table().to_csv(config.RESULTS / "codebook.csv", index=False)
    summary = {
        "source": f"UCI Machine Learning Repository, dataset id {config.UCI_DATASET_ID}",
        "doi": config.DATASET_DOI, "licence": config.DATASET_LICENCE,
        "licence_checked_on": config.LICENCE_CHECKED_ON,
        "sha256_german_data": data.sha256_of(config.RAW_FILE),
        "n_rows": int(len(df)), "n_attributes": len(data.FEATURES),
        "n_numerical": len(data.NUMERICAL), "n_categorical": len(data.CATEGORICAL),
        "missing_values": int(df[data.FEATURES].isna().sum().sum()),
        "class_counts": {"good (y=0)": int((df.y == 0).sum()), "bad (y=1)": int((df.y == 1).sum())},
        "personal_status_counts": df.personal_status_sex.value_counts().sort_index().to_dict(),
        "sex_counts": df.sex.value_counts().to_dict(),
        "age_group_counts": df.age_group.value_counts().to_dict(),
        "foreign_worker_counts": df.foreign_worker.value_counts().sort_index().to_dict(),
        "bad_rate_by_sex": df.groupby("sex").y.mean().round(4).to_dict(),
        "bad_rate_by_age_group": df.groupby("age_group").y.mean().round(4).to_dict(),
    }
    (config.RESULTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return df


def stage_splits(df) -> dict:
    payload = data.save_splits(df.y.to_numpy())
    rows = []
    for seed, s in payload["splits"].items():
        for part, idx in s.items():
            yy = df.y.to_numpy()[idx]
            rows.append({"seed": int(seed), "part": part, "n": len(idx), "n_bad": int(yy.sum()),
                         "bad_rate": round(float(yy.mean()), 4)})
    data.pd.DataFrame(rows).to_csv(config.RESULTS / "split_summary.csv", index=False)
    return payload


def stage_week1(df) -> None:
    data.dikw_table(df, index=0).to_csv(config.RESULTS / "dikw_table.csv", index=False)
    split = data.load_splits(config.SEED)
    table, info = timing.loop_vs_vector(df, split["train"])
    table.to_csv(config.RESULTS / "timing.csv", index=False)
    (config.RESULTS / "timing.json").write_text(json.dumps(info, indent=2))
    print(table.to_string(index=False))
    for step, v in info.items():
        print(f"{step}: allclose={v['allclose']}  speed-up={v['speedup_mean']:.1f}x")


def stage_week2() -> None:
    design.peas_table().to_csv(config.RESULTS / "peas.csv", index=False)
    design.task_environment_table().to_csv(config.RESULTS / "task_environment.csv", index=False)


def stage_rules(df) -> None:
    """Rule list and firing frequencies on training and validation rows (test set: Phase 4)."""
    split = data.load_splits(config.SEED)
    rules.rules_table().to_csv(config.RESULTS / "rules.csv", index=False)
    rules.base_facts_table().to_csv(config.RESULTS / "rule_base_facts.csv", index=False)
    freq = []
    for part in ("train", "val"):
        f = rules.firing_frequencies(df.iloc[split[part]])
        f.insert(0, "split", part)
        freq.append(f)
    pd.concat(freq).to_csv(config.RESULTS / "rule_firing_train_val.csv", index=False)


def stage_naive_bayes(df) -> dict:
    """Select n_bins on validation expected cost, for both input variants; reference check."""
    from sklearn.naive_bayes import CategoricalNB   # reference comparison only, never in the agent
    split = data.load_splits(config.SEED)
    tr, va = df.iloc[split["train"]], df.iloc[split["val"]]
    rows, chosen = [], {}
    for variant, exclude in (("all_attributes", ()), ("no_protected", config.PROTECTED_ATTRIBUTES)):
        for n_bins in (3, 5, 8):
            sc = fit_naive_bayes(tr, tr.y.to_numpy(), exclude=exclude, n_bins=n_bins)
            p = sc.model.predict_proba(sc.pipeline.discretise(va))
            t_best, _ = metrics.best_threshold(va.y, p)
            for kind, t in (("theoretical_1/6", config.THEORETICAL_THRESHOLD), ("validation_optimal", t_best)):
                rows.append({"variant": variant, "n_bins": n_bins, "threshold_kind": kind,
                             **metrics.classification_summary(va.y, p, t)})
    sel = pd.DataFrame(rows)
    sel.to_csv(config.RESULTS / "nb_validation_selection.csv", index=False)
    for variant in ("all_attributes", "no_protected"):
        best = (sel[(sel.variant == variant) & (sel.threshold_kind == "validation_optimal")]
                .sort_values(["expected_cost", "n_bins"]).iloc[0])
        chosen[variant] = {"n_bins": int(best.n_bins), "threshold": float(best.threshold),
                           "val_expected_cost": float(best.expected_cost)}
    # reference check on identical discretised inputs
    sc = fit_naive_bayes(tr, tr.y.to_numpy(), n_bins=chosen["all_attributes"]["n_bins"])
    pipe = sc.pipeline
    ref = CategoricalNB(alpha=1.0, min_categories=pipe.n_levels_).fit(pipe.discretise(tr), tr.y)
    diff = np.abs(sc.model.predict_proba(pipe.discretise(va)) - ref.predict_proba(pipe.discretise(va))[:, 1])
    chosen["reference_check"] = {"reference": "sklearn.naive_bayes.CategoricalNB(alpha=1)",
                                 "max_abs_diff_val_proba": float(diff.max())}
    (config.RESULTS / "nb_selected.json").write_text(json.dumps(chosen, indent=2))
    return chosen


def stage_search(df, nb_choice: dict) -> None:
    """UCS versus A* on every validation applicant the temporary scorer would reject.

    Temporary scorer: Naive Bayes (all attributes) with its validation-selected bins
    and threshold. The test set is not touched until the final evaluation (Phase 4).
    """
    search.cost_table().to_csv(config.RESULTS / "counterfactual_cost_table.csv", index=False)
    split = data.load_splits(config.SEED)
    tr, va = df.iloc[split["train"]], df.iloc[split["val"]]
    sc = fit_naive_bayes(tr, tr.y.to_numpy(), n_bins=nb_choice["n_bins"])
    thr = nb_choice["threshold"]
    p = sc.model.predict_proba(sc.pipeline.discretise(va))
    rejected = va[p > thr]
    p_rejected = p[p > thr]
    rows, examples = [], []
    for (idx, row), p_i in zip(rejected.iterrows(), p_rejected):   # one search per applicant
        rec = row[data.FEATURES].to_dict()
        res = {alg: search.counterfactual_search(rec, sc, thr, alg) for alg in ("ucs", "astar")}
        rows.append({"row": int(idx), "p_bad": float(p_i),
                     "found": res["astar"].found, "status_ucs": res["ucs"].status,
                     "status_astar": res["astar"].status,
                     "cost_ucs": res["ucs"].cost, "cost_astar": res["astar"].cost,
                     "nodes_ucs": res["ucs"].nodes_expanded, "nodes_astar": res["astar"].nodes_expanded,
                     "runtime_ms_ucs": res["ucs"].runtime_s * 1e3, "runtime_ms_astar": res["astar"].runtime_s * 1e3,
                     "n_changed": len(res["astar"].changes), "actions": "+".join(res["astar"].actions)})
        if res["astar"].found:
            examples.append({"row": int(idx), "explanation": search.describe(res["astar"]),
                             "cost": res["astar"].cost, "n_changed": len(res["astar"].changes)})
    per = pd.DataFrame(rows)
    per.to_csv(config.RESULTS / "search_ucs_vs_astar_val.csv", index=False)
    both = per[per.found]
    costs_equal = (per.cost_ucs.fillna(-1) == per.cost_astar.fillna(-1))
    summary = {
        "scorer": f"Naive Bayes (n_bins={nb_choice['n_bins']}), threshold {thr}",
        "split": "validation (seed 42)", "n_rejected": int(len(per)),
        "n_found": int(per.found.sum()),
        "n_not_found": {k: int(v) for k, v in per[~per.found].status_astar.value_counts().items()},
        "n_cost_differs_ucs_vs_astar": int((~costs_equal).sum()),
        "mean_cost_found": float(both.cost_astar.mean()) if len(both) else None,
        "mean_attributes_changed_found": float(both.n_changed.mean()) if len(both) else None,
        "nodes_expanded_mean": {"ucs": float(per.nodes_ucs.mean()), "astar": float(per.nodes_astar.mean())},
        "nodes_expanded_median": {"ucs": float(per.nodes_ucs.median()), "astar": float(per.nodes_astar.median())},
        "runtime_ms_mean": {"ucs": float(per.runtime_ms_ucs.mean()), "astar": float(per.runtime_ms_astar.mean())},
        "cost_cap": config.SEARCH_COST_CAP, "node_cap": config.SEARCH_NODE_CAP,
    }
    (config.RESULTS / "search_summary_val.json").write_text(json.dumps(summary, indent=2))
    # three preview examples: the cheapest, a median-cost and the most expensive found case
    ex = pd.DataFrame(examples).sort_values(["cost", "row"]).reset_index(drop=True)
    if len(ex) >= 3:
        ex = ex.iloc[[0, len(ex) // 2, len(ex) - 1]]
    ex.to_csv(config.RESULTS / "counterfactual_examples_val.csv", index=False)
    print(json.dumps(summary, indent=2))


def main() -> None:
    for d in (config.RESULTS, config.FIGURES, config.MODELS, config.LOGS, config.DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)
    df = stage_data()
    stage_splits(df)
    stage_week1(df)
    stage_week2()
    stage_rules(df)
    nb_choice = stage_naive_bayes(df)
    stage_search(df, nb_choice["all_attributes"])
    print("run_all: Phase 1 and 2 stages complete; outputs in results/")


if __name__ == "__main__":
    main()
