"""Phase 4: integration and final evaluation. The test set is read here, once.

Called from run_all.py with the seed-42 selection already made on validation data.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from credit_assistant import data, evaluation, experiments, metrics, persistence, plots, rules, search
from credit_assistant.agent import REFER, ScreeningAgent, input_spec

VARIANTS = {"all_attributes": (), "no_protected": config.PROTECTED_ATTRIBUTES}
FAMILY_NAMES = {"logistic_regression": "Logistic regression", "naive_bayes": "Naive Bayes",
                "perceptron": "Perceptron", "mlp": "MLP", "agent": "Agent (rules + selected model)"}


def _cols(df):
    return {c: df[c].to_numpy() for c in data.FEATURES}


# --------------------------------------------------------------------------- integration
def build_agents(df, sel42) -> dict:
    """Save each variant's selected model to models/ and reload it, as the demo will."""
    split = data.load_splits(config.SEED)
    tr = df.iloc[split["train"]]
    ranges, cats = input_spec(tr)
    agents = {}
    for variant in VARIANTS:
        fam = sel42[variant]["_selected"]
        b = sel42[variant][fam]
        mid = f"{fam}:{variant}:seed{config.SEED}"
        meta = {"model_id": mid, "family": fam, "variant": variant, "config": b["config"],
                "val_expected_cost": b["val_expected_cost"], "seed": config.SEED,
                "trained_on": "training rows of data/processed/splits.json (seed 42)"}
        path = config.MODELS / f"agent_model_{variant}.json"
        persistence.save_agent_model(path, b["scorer"], b["threshold"], ranges, cats, meta)
        agents[variant] = ScreeningAgent.from_saved(persistence.load_agent_model(path))
    (config.MODELS / "agent_model.json").write_text((config.MODELS / "agent_model_all_attributes.json").read_text())
    return agents


def choose_demo_applicants(df, agent) -> dict:
    """Three prepared applicants from the validation set (not the test set)."""
    va = df.iloc[data.load_splits(config.SEED)["val"]]
    out = agent.screen_batch(va)
    out["y"] = va.y.to_numpy()
    approve = out[(out.decision == "APPROVE")].sort_values("p_bad").iloc[0]
    no_rule = ~out.referral_reasons.fillna("").str.contains("hard-reject|requires review")
    border = out[no_rule & (out.proposed_outcome != "abstain")].assign(gap=lambda x: (x.p_bad - x.threshold).abs())
    border = border.sort_values("gap").iloc[0]
    rej = out[(out.proposed_outcome == "reject") & (out.cf_found == True)].sort_values(["cf_cost", "row"])  # noqa: E712
    rej = rej.iloc[len(rej) // 2]
    picks = {"clear_approval": approve, "borderline": border, "rejection_with_counterfactual": rej}
    demo = {k: {"source_row": int(v.row), "split": "validation",
                "application": {a: (df.loc[v.row, a].item() if hasattr(df.loc[v.row, a], "item") else df.loc[v.row, a])
                                for a in data.FEATURES}} for k, v in picks.items()}
    (config.MODELS / "demo_applicants.json").write_text(json.dumps(demo, indent=1))
    return demo


# --------------------------------------------------------------------------- repeated seeds
def _test_rows(df, split, sel, variant, seed):
    te = df.iloc[split["test"]]
    y = te.y.to_numpy()
    rows, preds = [], {}
    for fam in experiments.GRIDS:
        b = sel[fam]
        s = experiments.risk_scores(fam, b["scorer"], te)
        summ = metrics.classification_summary(y, s, b["threshold"])
        rows.append({"seed": seed, "variant": variant, "model": fam, "config": repr(b["config"]), **summ})
        preds[fam] = metrics.predict_reject(s, b["threshold"])
    fam = sel["_selected"]
    b = sel[fam]
    p = experiments.risk_scores(fam, b["scorer"], te)
    facts, _ = rules.forward_chain_batch(_cols(te))
    pred = ((p > b["threshold"]) | facts[rules.HARD_REJECT]).astype(np.int64)
    referred = pred.astype(bool) | facts[rules.REFER] | (np.abs(p - b["threshold"]) <= 0.01)
    summ = metrics.classification_summary(y, p, b["threshold"])
    cm = metrics.confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel()
    summ.update({"expected_cost": metrics.expected_cost(y, pred), "accuracy": float((tp + tn) / len(y)),
                 "recall_bad": float(tp / (tp + fn)), "precision_bad": float(tp / (tp + fp)) if tp + fp else np.nan,
                 "reject_rate": float(pred.mean()), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    rows.append({"seed": seed, "variant": variant, "model": "agent", "config": f"rules + {fam}", **summ,
                 "referral_share": float(referred.mean())})
    for name, const in (("baseline_reject_all", 1), ("baseline_approve_all", 0)):
        pr = np.full(len(y), const)
        cm = metrics.confusion_matrix(y, pr); tn, fp, fn, tp = cm.ravel()
        rows.append({"seed": seed, "variant": variant, "model": name, "config": "constant",
                     "expected_cost": metrics.expected_cost(y, pr), "accuracy": float((tp + tn) / len(y)),
                     "recall_bad": float(tp / (tp + fn)), "reject_rate": float(const),
                     "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    preds["agent"] = pred
    return rows, preds, te


def repeated_seeds(df, sel42):
    rows, fair_rows, preds42 = [], [], {}
    for seed in config.SEEDS:                         # orchestration loop over seeds
        split = data.load_splits(seed)
        for variant, exclude in VARIANTS.items():
            sel = sel42[variant] if seed == config.SEED else experiments.select(df, split, exclude, seed)[0]
            r, preds, te = _test_rows(df, split, sel, variant, seed)
            for x in r:
                x["selected_family"] = sel["_selected"]
            rows += r
            if seed == config.SEED:
                preds42[variant] = (preds, te)
            one = np.ones((1, len(te)))
            for fam, pred in preds.items():
                g = evaluation.group_table(te.y.to_numpy(), pred, te, one)
                g = g[g.group.str.startswith("difference")]
                for _, gr in g.iterrows():
                    fair_rows.append({"seed": seed, "variant": variant, "model": fam, "attribute": gr.attribute,
                                      **{k: gr[k] for k in ("approval_rate", "fpr", "fnr", "expected_cost")}})
        print(f"  seed {seed} done")
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(config.RESULTS / "test_metrics_per_seed.csv", index=False)
    keys = ["expected_cost", "accuracy", "recall_bad", "precision_bad", "auc", "reject_rate"]
    agg = per_seed.groupby(["variant", "model"])[keys].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["referral_share_mean"] = agg.apply(
        lambda r: per_seed[(per_seed.variant == r.variant) & (per_seed.model == r.model)]["referral_share"].mean(), axis=1)
    agg.to_csv(config.RESULTS / "model_comparison_5seeds.csv", index=False)
    fair = pd.DataFrame(fair_rows)
    fair.to_csv(config.RESULTS / "fairness_gaps_per_seed.csv", index=False)
    fagg = fair.groupby(["variant", "model", "attribute"])[["approval_rate", "fpr", "fnr", "expected_cost"]].agg(["mean", "std"])
    fagg.columns = [f"gap_{a}_{b}" for a, b in fagg.columns]
    fagg.reset_index().to_csv(config.RESULTS / "fairness_gaps_5seeds.csv", index=False)
    return per_seed, agg, preds42


def seed42_bootstrap(preds42):
    rows, fair = [], []
    for variant, (preds, te) in preds42.items():
        y = te.y.to_numpy()
        W = evaluation.multiplicity_matrix(len(y))
        for fam, pred in preds.items():
            rows.append({"variant": variant, "model": fam, "n_test": len(y), **evaluation.overall_with_ci(y, pred, W)})
            g = evaluation.group_table(y, pred, te, W)
            g.insert(0, "model", fam); g.insert(0, "variant", variant)
            fair.append(g)
    pd.DataFrame(rows).to_csv(config.RESULTS / "test_metrics_seed42_ci.csv", index=False)
    fairness = pd.concat(fair)
    fairness.to_csv(config.RESULTS / "fairness_seed42_ci.csv", index=False)
    return fairness


# --------------------------------------------------------------------------- agent on the test set
def agent_on_test(df, agents) -> dict:
    split = data.load_splits(config.SEED)
    te, tr = df.iloc[split["test"]], df.iloc[split["train"]]
    outs = {}
    summary = {}
    for variant, ag in agents.items():
        log = config.LOGS / f"audit_test_{variant}.jsonl"
        log.unlink(missing_ok=True)
        ag.audit_path = log
        out = ag.screen_batch(te)
        out.insert(2, "y", te.y.to_numpy()); out.insert(3, "age_group", te.age_group.to_numpy())
        out.insert(4, "sex", te.sex.to_numpy())
        name = "agent_decisions.csv" if variant == "all_attributes" else f"agent_decisions_{variant}.csv"
        out.to_csv(config.RESULTS / name, index=False)
        outs[variant] = out
        reasons = out.referral_reasons.fillna("")
        summary[variant] = {
            "model": ag.model_id, "threshold": ag.threshold, "band": ag.band, "n_test": len(out),
            "decisions": out.decision.value_counts().to_dict(),
            "proposed_outcomes": out.proposed_outcome.value_counts().to_dict(),
            "referral_share": float((out.decision == REFER).mean()),
            "referred_for_proposed_rejection": int((out.proposed_outcome == "reject").sum()),
            "referred_by_hard_reject_rule": int(reasons.str.contains("hard-reject").sum()),
            "referred_by_review_rule": int(reasons.str.contains("requires review").sum()),
            "referred_by_uncertainty_band": int(reasons.str.contains("uncertainty band").sum()),
            "abstained": int((out.proposed_outcome == "abstain").sum()),
            "approved_share": float((out.decision == "APPROVE").mean()),
            "expected_cost_of_proposals": metrics.expected_cost(
                out.y, out.proposed_outcome.isin(["reject", "abstain"]).astype(int)),
            "expected_cost_note": "proposed rejections and abstentions counted as predicted bad",
            "bad_rate_among_approved": float(out[out.decision == "APPROVE"].y.mean()),
            "audit_log": str(log.relative_to(config.ROOT)), "audit_entries": sum(1 for _ in open(log)),
        }
    (config.RESULTS / "agent_summary_test.json").write_text(json.dumps(summary, indent=2))
    return outs


def counterfactual_realism(df, agents, outs) -> None:
    split = data.load_splits(config.SEED)
    te, tr = df.iloc[split["test"]], df.iloc[split["train"]]
    rows, by_group, checks_all = [], [], []
    for variant, ag in agents.items():
        out = outs[variant]
        rej = out[out.proposed_outcome == "reject"].copy()
        pipe = ag.scorer.pipeline
        # plausibility reference: training applicants the agent's model would approve
        p_tr = ag.scorer.proba_cols(pipe.cols(tr))
        hr_tr = rules.hard_reject_mask(_cols(tr))
        approved = tr[(p_tr <= ag.threshold) & ~hr_tr]
        R = pipe.transform(approved)
        typical = float(np.median(evaluation.nearest_distances(R, R, exclude_self=True)))
        found = rej[rej.cf_found == True]  # noqa: E712
        mods, chk = [], []
        for _, r in found.iterrows():
            orig = te.loc[r.row, data.FEATURES].to_dict()
            ch = {k: tuple(v) for k, v in json.loads(r.cf_changes).items()}
            c = evaluation.check_constraints(orig, ch)
            chk.append(c)
            m = dict(orig); m.update({k: v[1] for k, v in ch.items()})
            mods.append(m)
        Q = pipe.transform(pd.DataFrame(mods)) if mods else np.empty((0, R.shape[1]))
        d_cf = evaluation.nearest_distances(Q, R) if len(Q) else np.array([])
        d_orig = evaluation.nearest_distances(pipe.transform(te.loc[found.row]), R) if len(found) else np.array([])
        cdf = pd.DataFrame(chk)
        rows.append({
            "variant": variant, "n_proposed_rejections": int(len(rej)), "n_found": int(len(found)),
            "success_rate": float(len(found) / len(rej)) if len(rej) else np.nan,
            "not_found_by_status": json.dumps(rej[rej.cf_found != True].cf_status.value_counts().to_dict()),  # noqa: E712
            "mean_cost": float(found.cf_cost.mean()), "median_cost": float(found.cf_cost.median()),
            "mean_attributes_changed": float(found.cf_n_changed.mean()),
            "share_protected_unchanged": float(cdf.protected_ok.mean()) if len(cdf) else np.nan,
            "share_all_constraints_ok": float(cdf.all_ok.mean()) if len(cdf) else np.nan,
            "typical_nn_distance_approved_train": typical,
            "median_cf_distance_to_nearest_approved": float(np.median(d_cf)),
            "median_plausibility_ratio": float(np.median(d_cf) / typical),
            "share_cf_within_typical_distance": float(np.mean(d_cf <= typical)),
            "median_original_distance_to_nearest_approved": float(np.median(d_orig)),
        })
        rej_g = rej.assign(found=rej.cf_found == True)  # noqa: E712
        for attr in ("age_group", "sex"):
            for grp, sub in rej_g.groupby(attr):
                by_group.append({"variant": variant, "attribute": attr, "group": grp,
                                 "n_proposed_rejections": int(len(sub)), "success_rate": float(sub.found.mean()),
                                 "mean_cost_found": float(sub[sub.found].cf_cost.mean()) if sub.found.any() else np.nan,
                                 "mean_attributes_changed": float(sub[sub.found].cf_n_changed.mean())
                                 if sub.found.any() else np.nan})
    pd.DataFrame(rows).to_csv(config.RESULTS / "counterfactual_realism_test.csv", index=False)
    pd.DataFrame(by_group).to_csv(config.RESULTS / "counterfactual_by_group_test.csv", index=False)


def ucs_vs_astar_test(df, agent) -> None:
    te = df.iloc[data.load_splits(config.SEED)["test"]]
    p = agent.scorer.proba_cols(agent.scorer.pipeline.cols(te))
    hr = rules.hard_reject_mask(_cols(te))
    rej = te[(p > agent.threshold) | hr]
    rows = []
    for idx, row in rej.iterrows():
        rec = row[data.FEATURES].to_dict()
        res = {a: search.counterfactual_search(rec, agent.scorer, agent.threshold, a) for a in ("ucs", "astar")}
        rows.append({"row": int(idx), "found_ucs": res["ucs"].found, "found_astar": res["astar"].found,
                     "status": res["astar"].status, "cost_ucs": res["ucs"].cost, "cost_astar": res["astar"].cost,
                     "nodes_ucs": res["ucs"].nodes_expanded, "nodes_astar": res["astar"].nodes_expanded,
                     "runtime_ms_ucs": res["ucs"].runtime_s * 1e3, "runtime_ms_astar": res["astar"].runtime_s * 1e3})
    per = pd.DataFrame(rows)
    per.to_csv(config.RESULTS / "search_ucs_vs_astar_test.csv", index=False)
    same = per.cost_ucs.fillna(-1) == per.cost_astar.fillna(-1)
    summ = {"scorer": agent.model_id, "threshold": agent.threshold, "n_rejected_test": int(len(per)),
            "n_found": int(per.found_astar.sum()), "n_cost_differs": int((~same).sum()),
            "n_found_differs": int((per.found_ucs != per.found_astar).sum()),
            "nodes_expanded_mean": {"ucs": float(per.nodes_ucs.mean()), "astar": float(per.nodes_astar.mean())},
            "nodes_expanded_median": {"ucs": float(per.nodes_ucs.median()), "astar": float(per.nodes_astar.median())},
            "runtime_ms_mean": {"ucs": float(per.runtime_ms_ucs.mean()), "astar": float(per.runtime_ms_astar.mean())},
            "mean_path_cost_found": float(per[per.found_astar].cost_astar.mean()),
            "heuristic_r": search.max_drop_per_cost(agent.scorer, rej.iloc[0][data.FEATURES].to_dict())}
    (config.RESULTS / "search_summary_test.json").write_text(json.dumps(summ, indent=2))


def worked_examples(df, out) -> None:
    te = df.iloc[data.load_splits(config.SEED)["test"]]
    f = out[(out.proposed_outcome == "reject") & (out.cf_found == True)].sort_values(["cf_cost", "row"])  # noqa: E712
    if len(f) >= 3:
        f = f.iloc[[0, len(f) // 2, len(f) - 1]]
    rows = []
    for _, r in f.iterrows():
        ch = json.loads(r.cf_changes)
        parts = [evaluation.plain_change(a, v[0], v[1]) for a, v in ch.items()]
        verbs = "Changing " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1])
        rows.append({"test_row": int(r.row), "actual_class": "bad" if te.loc[r.row, "y"] == 1 else "good",
                     "risk_score": round(float(r.p_bad), 3), "risk_after": round(float(r.cf_p_final), 3),
                     "cost": r.cf_cost, "fired_rules": r.fired_rules,
                     "plain_language": f"{verbs} would change the decision."})
    pd.DataFrame(rows).to_csv(config.RESULTS / "counterfactual_examples_test.csv", index=False)


def rules_on_test(df) -> None:
    te = df.iloc[data.load_splits(config.SEED)["test"]]
    rules.firing_frequencies(te).to_csv(config.RESULTS / "rule_firing_test.csv", index=False)


def dikw_complete(df, agent) -> None:
    rec = df.iloc[0][data.FEATURES].to_dict()
    sc = agent.scorer
    agent_q = ScreeningAgent(sc, agent.threshold, {k: v for k, v in agent.ranges.items()},
                             {k: sorted(v) for k, v in agent.categories.items()}, band=agent.band,
                             model_id=agent.model_id)
    d = agent_q.screen(rec)
    terms = {a: float(sc.attribute_term(a, np.asarray([rec[a]]))[0]) for a in sc.pipeline.attributes} \
        if getattr(sc, "additive", False) else {}
    top = sorted(terms.items(), key=lambda kv: -abs(kv[1]))[:3]
    fired = ", ".join(t["rule"] for t in d.fired_rules) or "none"
    knowledge = (f"Rules fired: {fired}. Model ({agent.model_id}) weights applied to this record; largest logit "
                 "contributions: " + "; ".join(f"{a} {v:+.2f}" for a, v in top) + ".")
    wisdom = (f"{d.decision} (proposed {d.proposed_outcome}); risk score {d.p_bad:.3f} against threshold "
              f"{d.threshold:.2f} chosen to minimise the 5:1 expected cost." +
              (" Counterfactual: " + d.counterfactual["text"] if d.counterfactual else ""))
    data.dikw_table(df, 0, knowledge, wisdom).to_csv(config.RESULTS / "dikw_table.csv", index=False)


# --------------------------------------------------------------------------- figures
def figures(agg, fairness, outs) -> None:
    order = ["logistic_regression", "naive_bayes", "perceptron", "mlp", "agent"]
    fig, ax = plots.new((6.4, 3.4))
    for k, (variant, label) in enumerate((("all_attributes", "All 20 attributes"),
                                          ("no_protected", "Without protected attributes"))):
        sub = agg[agg.variant == variant].set_index("model").loc[order]
        x = np.arange(len(order)) + (k - 0.5) * 0.22
        ax.errorbar(x, sub.expected_cost_mean, yerr=sub.expected_cost_std, fmt="o", ms=6, capsize=3,
                    color=plots.SERIES[k], label=label, mec="white", mew=1.2, lw=1.5)
    base = agg[agg.model == "baseline_reject_all"].expected_cost_mean.mean()
    ax.axhline(base, color=plots.TEXT2, ls="--", lw=1)
    ax.text(0.99, base + 0.003, f"baseline: reject everyone ({base:.2f})", transform=ax.get_yaxis_transform(),
            fontsize=8, color=plots.TEXT2, ha="right", va="bottom")
    ax.set_ylim(top=base + 0.045)
    ax.set_xticks(np.arange(len(order)), [FAMILY_NAMES[m].replace(" (", "\n(") for m in order], fontsize=8)
    ax.set(ylabel="Test expected cost per applicant", title="Test expected cost across seeds 42 to 46 (mean +/- SD)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    plots.save(fig, "fig3_model_comparison_5seeds.png")

    fam = "agent"
    fig, axes = plots.plt.subplots(1, 2, figsize=(6.6, 3.2), constrained_layout=True, sharey=True)
    groups = ["under_25", "25_plus", "female", "male"]
    labels = ["Under 25", "25 and over", "Female", "Male"]
    for ax, metric, title in zip(axes, ("fpr", "fnr"), ("False-positive rate\n(good applicants proposed for rejection)",
                                                       "False-negative rate\n(bad applicants approved)")):
        for k, (variant, label) in enumerate((("all_attributes", "All attributes"), ("no_protected", "No protected"))):
            sub = fairness[(fairness.variant == variant) & (fairness.model == fam)].set_index("group").loc[groups]
            x = np.arange(len(groups)) + (k - 0.5) * 0.25
            err = np.vstack([sub[metric] - sub[f"{metric}_ci_low"], sub[f"{metric}_ci_high"] - sub[metric]])
            ax.errorbar(x, sub[metric], yerr=err, fmt="o", ms=5, capsize=3, color=plots.SERIES[k], label=label,
                        mec="white", mew=1.0, lw=1.2)
        ax.set_xticks(np.arange(len(groups)), labels, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Rate (test set, seed 42; 95% bootstrap CI)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Agent error rates by group", fontsize=10)
    plots.save(fig, "fig4_fairness_agent.png")

    out = outs["all_attributes"]
    f = out[out.cf_found == True]  # noqa: E712
    fig, ax = plots.new((6.0, 3.0))
    bins = np.arange(0.5, config.SEARCH_COST_CAP + 1.5, 1)
    ax.hist(f.cf_cost, bins=bins, color=plots.SERIES[0], edgecolor="white", linewidth=1.5)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="Counterfactual cost (sum of action costs)", ylabel="Applicants",
           title=f"Cheapest counterfactual cost (test set; found for {len(f)} of "
                 f"{int((out.proposed_outcome == 'reject').sum())} proposed rejections)")
    ax.set_xticks(range(1, config.SEARCH_COST_CAP + 1))
    plots.save(fig, "figF4_counterfactual_costs.png")


def run(df, sel42) -> None:
    agents = build_agents(df, sel42)
    choose_demo_applicants(df, agents["all_attributes"])
    print("Phase 4: repeated seeds")
    per_seed, agg, preds42 = repeated_seeds(df, sel42)
    fairness = seed42_bootstrap(preds42)
    outs = agent_on_test(df, agents)
    counterfactual_realism(df, agents, outs)
    ucs_vs_astar_test(df, agents["all_attributes"])
    worked_examples(df, outs["all_attributes"])
    rules_on_test(df)
    dikw_complete(df, agents["all_attributes"])
    figures(agg, fairness, outs)
