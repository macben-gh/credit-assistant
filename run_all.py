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
from credit_assistant import experiments, final_evaluation, gradcheck, mlp, plots  # noqa: E402
from credit_assistant.logistic import LogisticRegression  # noqa: E402
from credit_assistant.perceptron import Perceptron, lp_separable  # noqa: E402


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


def stage_gradient_check(df) -> None:
    """Central differences, eps = 1e-5, float64, small batch, L2 switched on."""
    split = data.load_splits(config.SEED)
    tr = df.iloc[split["train"]]
    from credit_assistant.pipeline import Pipeline
    X = Pipeline().fit(tr).transform(tr)
    y = tr.y.to_numpy(dtype=np.float64)
    rng = np.random.default_rng(config.SEED)
    batch = rng.choice(len(y), size=16, replace=False)
    Xb, yb, lam, eps = X[batch], y[batch], 1e-2, 1e-5
    P = mlp.init_params(X.shape[1], 8, rng)
    res_mlp = gradcheck.compare(mlp.gradients(P, Xb, yb, lam),
                                gradcheck.numerical_gradient(lambda q: mlp.loss(q, Xb, yb, lam), P, eps))
    lr = LogisticRegression(lam=lam)
    q = {"w": rng.normal(0, 0.1, X.shape[1]), "b": np.array([0.1])}
    gw, gb = lr.gradient(Xb, yb, q["w"], q["b"][0])
    res_lr = gradcheck.compare({"w": gw, "b": np.array([gb])}, gradcheck.numerical_gradient(
        lambda t: lr.loss(Xb, yb, t["w"], t["b"][0]), q, eps))
    lines = ["Gradient check: central differences, epsilon = 1e-5, float64",
             f"Batch: 16 training rows drawn with seed {config.SEED}; L2 strength lambda = {lam} (on).",
             "max_rel_error = max_j |g_a - g_n| / max(|g_a|, |g_n|); norm_rel_error = ||g_a - g_n|| / (||g_a|| + ||g_n||)",
             "Guide: < 1e-7 good; > 1e-5 indicates a bug.", ""]
    for title, res in (("MLP (61 inputs, 8 tanh hidden units, sigmoid output)", res_mlp),
                       ("Logistic regression", res_lr)):
        lines.append(title)
        lines.append(f"{'tensor':<8}{'shape':<12}{'n':>6}{'max_rel_error':>16}{'norm_rel_error':>16}{'max_abs_error':>16}")
        for k, r in res.items():
            lines.append(f"{k:<8}{str(tuple(r['shape'])):<12}{r['n']:>6}{r['max_rel_error']:>16.3e}"
                         f"{r['norm_rel_error']:>16.3e}{r['max_abs_error']:>16.3e}")
        lines.append("")
    (config.RESULTS / "gradient_check.txt").write_text("\n".join(lines))
    (config.RESULTS / "gradient_check.json").write_text(json.dumps({"mlp": res_mlp, "logistic": res_lr}, indent=2))
    print("\n".join(lines))


def stage_models(df) -> dict:
    """Weeks 5 to 7 on the canonical split: grids, thresholds, separability, selection, figures."""
    split = data.load_splits(config.SEED)
    tr, va = df.iloc[split["train"]], df.iloc[split["val"]]
    variants = {"all_attributes": (), "no_protected": config.PROTECTED_ATTRIBUTES}
    out, grids, sel_rows = {}, [], []
    for variant, exclude in variants.items():
        best, grid = experiments.select(df, split, exclude, config.SEED)
        grid.insert(0, "variant", variant)
        grids.append(grid)
        for fam in experiments.GRIDS:
            b = best[fam]
            sel_rows.append({"variant": variant, "model": fam, "config": repr(b["config"]),
                             **metrics.classification_summary(va.y, b["val_scores"], b["threshold"]),
                             "selected": fam == best["_selected"]})
        out[variant] = best
    pd.concat(grids).to_csv(config.RESULTS / "model_grid_val.csv", index=False)
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(config.RESULTS / "model_selection_val.csv", index=False)
    chosen = {v: {"model": out[v]["_selected"], "config": out[v][out[v]["_selected"]]["config"],
                  "threshold": out[v][out[v]["_selected"]]["threshold"],
                  "val_expected_cost": out[v][out[v]["_selected"]]["val_expected_cost"]} for v in variants}
    (config.RESULTS / "selected_model.json").write_text(json.dumps(chosen, indent=2))
    print(sel[["variant", "model", "config", "threshold", "expected_cost", "accuracy", "recall_bad", "auc",
               "selected"]].round(3).to_string(index=False))

    best = out["all_attributes"]
    # ---- logistic regression: convergence, monotone loss, reference comparison (reference only)
    lr_sc = best["logistic_regression"]["scorer"]
    m = lr_sc.model
    from sklearn.linear_model import LogisticRegression as SkLR
    Xtr, Xva = lr_sc.pipeline.transform(tr), lr_sc.pipeline.transform(va)
    ref = (SkLR(C=1.0 / (len(tr) * m.lam), tol=1e-10, max_iter=100_000) if m.lam > 0
           else SkLR(penalty=None, tol=1e-10, max_iter=100_000)).fit(Xtr, tr.y)
    lr_info = {"lam": m.lam, "learning_rate": m.lr_, "epochs": m.epochs_, "converged": m.converged_,
               "final_loss": float(m.loss_history_[-1]),
               "loss_monotone_non_increasing": bool(np.all(np.diff(m.loss_history_) <= 1e-15)),
               "reference": "sklearn LogisticRegression, C = 1 / (n * lam)",
               "max_abs_diff_val_proba": float(np.abs(m.predict_proba(Xva) - ref.predict_proba(Xva)[:, 1]).max()),
               "max_abs_diff_coef": float(np.abs(m.w_ - ref.coef_[0]).max())}
    (config.RESULTS / "logistic_training.json").write_text(json.dumps(lr_info, indent=2))
    fig, ax = plots.new()
    h = m.loss_history_
    ax.plot(np.arange(len(h)), h, color=plots.SERIES[0])
    ax.set(xlabel="Epoch (0 = initial weights)", ylabel="Training loss (BCE + L2)",
           title=f"Logistic regression training loss (lambda = {m.lam:g}, learning rate {m.lr_:.3f})")
    plots.save(fig, "figF1_lr_training_loss.png")

    # ---- threshold versus validation expected cost for the probabilistic models
    fig, ax = plots.new()
    names = {"logistic_regression": "Logistic regression", "naive_bayes": "Naive Bayes", "mlp": "MLP"}
    for color, fam in zip(plots.SERIES, ("logistic_regression", "naive_bayes", "mlp")):
        c = metrics.threshold_sweep(va.y, best[fam]["val_scores"])
        i = int(np.argmin(c))
        ax.plot(metrics.THRESHOLD_GRID, c, color=color,
                label=f"{names[fam]} (minimum {c[i]:.3f} at {metrics.THRESHOLD_GRID[i]:.2f})")
        ax.plot([metrics.THRESHOLD_GRID[i]], [c[i]], "o", ms=5, color=color, mec="white", mew=1.5)
    ax.axvline(config.THEORETICAL_THRESHOLD, color=plots.TEXT2, ls="--", lw=1)
    ax.annotate("theoretical 1/6", (config.THEORETICAL_THRESHOLD, ax.get_ylim()[1]), xytext=(4, -10),
                textcoords="offset points", fontsize=8, color=plots.TEXT2)
    ax.set(xlabel="Decision threshold on P(bad)", ylabel="Validation expected cost per applicant",
           title="Expected cost versus threshold (validation set, seed 42)")
    ax.legend(loc="lower right", fontsize=8)
    plots.save(fig, "fig2_threshold_cost_val.png")

    # ---- perceptron: errors per epoch and separability evidence
    pipe = best["perceptron"]["scorer"].pipeline
    Xtr = pipe.transform(tr)
    plain = Perceptron(max_epochs=1000, pocket=False, seed=config.SEED).fit(Xtr, tr.y.to_numpy())
    lp = lp_separable(Xtr, tr.y.to_numpy())
    sep = {"data": "training rows, seed 42, all attributes, one-hot + standardised (61 features)",
           "perceptron_max_epochs": 1000, "perceptron_reached_zero_errors": plain.separated_epoch_ is not None,
           "perceptron_min_end_of_epoch_errors": int(plain.errors_per_epoch_.min()),
           "perceptron_final_epoch_errors": int(plain.errors_per_epoch_[-1]),
           "pocket_train_errors": int(best["perceptron"]["scorer"].model.train_errors_),
           "n_train": int(len(tr)), "lp_cross_check": lp,
           "verdict": "linearly separable" if (lp["separable"] or plain.separated_epoch_) else "not linearly separable"}
    (config.RESULTS / "perceptron_separability.json").write_text(json.dumps(sep, indent=2))
    pd.DataFrame({"epoch": np.arange(1, len(plain.errors_per_epoch_) + 1),
                  "updates_during_epoch": plain.updates_per_epoch_,
                  "errors_end_of_epoch": plain.errors_per_epoch_}).to_csv(
        config.RESULTS / "perceptron_errors_per_epoch.csv", index=False)
    fig, ax = plots.new()
    e = plain.errors_per_epoch_
    ax.plot(np.arange(1, len(e) + 1), e, color=plots.SERIES[0], lw=0.8)
    j = int(np.argmin(e))
    plots.end_label(ax, j + 1, e[j], f"minimum {e[j]} errors (epoch {j + 1})", plots.SERIES[0])
    ax.set_ylim(0, None)
    ax.set(xlabel="Epoch", ylabel=f"Training rows misclassified (of {len(tr)})",
           title="Perceptron training errors per epoch (no zero-error epoch in 1,000)")
    plots.save(fig, "figF2_perceptron_errors.png")

    # ---- MLP: training and validation loss of the selected configuration
    mm = best["mlp"]["scorer"].model
    fig, ax = plots.new()
    ep = np.arange(1, mm.epochs_run_ + 1)
    ax.plot(ep, mm.train_loss_history_, color=plots.SERIES[0], label="Training (BCE + L2)")
    ax.plot(ep, mm.val_loss_history_, color=plots.SERIES[1], label="Validation (BCE)")
    ax.axvline(mm.best_epoch_, color=plots.TEXT2, ls="--", lw=1)
    ax.annotate(f"best validation epoch {mm.best_epoch_} (weights restored)", (mm.best_epoch_, ax.get_ylim()[0]),
                xytext=(-4, 8), textcoords="offset points", fontsize=8, color=plots.TEXT2, ha="right")
    ax.set(xlabel="Epoch", ylabel="Loss",
           title=f"MLP loss ({mm.n_hidden} hidden units, lambda = {mm.lam:g})")
    ax.legend(loc="upper right")
    plots.save(fig, "figF3_mlp_loss.png")
    return out


def main() -> None:
    for d in (config.RESULTS, config.FIGURES, config.MODELS, config.LOGS, config.DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)
    df = stage_data()
    stage_splits(df)
    stage_week1(df)
    stage_week2()
    plots.architecture()
    stage_rules(df)
    nb_choice = stage_naive_bayes(df)
    stage_search(df, nb_choice["all_attributes"])
    stage_gradient_check(df)
    sel42 = stage_models(df)
    final_evaluation.run(df, sel42)
    print("run_all: complete; outputs in results/, figures/, models/ and logs/")


if __name__ == "__main__":
    main()
