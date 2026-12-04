"""Save and load fitted scorers as JSON (no pickle), so the demonstration needs no training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from credit_assistant.logistic import LogisticRegression, LogisticScorer
from credit_assistant.mlp import MLP, MLPScorer
from credit_assistant.naive_bayes import NaiveBayes, NaiveBayesScorer
from credit_assistant.pipeline import Pipeline


def scorer_state(scorer) -> dict:
    st = {"family": scorer.name, "pipeline": scorer.pipeline.get_state()}
    m = scorer.model
    if scorer.name == "logistic_regression":
        st["params"] = {"w": m.w_.tolist(), "b": float(m.b_), "lam": m.lam}
    elif scorer.name == "mlp":
        st["params"] = {k: np.asarray(v).tolist() for k, v in m.params_.items()}
        st["params"].update({"n_hidden": m.n_hidden, "lam": m.lam})
    elif scorer.name == "naive_bayes":
        st["params"] = {"log_lik": m.log_lik_.tolist(), "log_prior": m.log_prior_.tolist(),
                        "n_levels": m.n_levels_.tolist(), "alpha": m.alpha}
    else:
        raise ValueError(f"cannot save scorer {scorer.name}")
    return st


def scorer_from_state(st: dict):
    pipe = Pipeline.from_state(st["pipeline"])
    p = st["params"]
    if st["family"] == "logistic_regression":
        m = LogisticRegression(lam=p["lam"]); m.w_ = np.asarray(p["w"]); m.b_ = float(p["b"])
        return LogisticScorer(pipe, m)
    if st["family"] == "mlp":
        m = MLP(n_hidden=p["n_hidden"], lam=p["lam"])
        m.params_ = {k: np.asarray(p[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2")}
        return MLPScorer(pipe, m)
    if st["family"] == "naive_bayes":
        m = NaiveBayes(alpha=p["alpha"]); m.log_lik_ = np.asarray(p["log_lik"])
        m.log_prior_ = np.asarray(p["log_prior"]); m.n_levels_ = np.asarray(p["n_levels"])
        return NaiveBayesScorer(pipe, m)
    raise ValueError(st["family"])


def save_agent_model(path: Path, scorer, threshold: float, ranges: dict, categories: dict, meta: dict) -> None:
    payload = {"scorer": scorer_state(scorer), "threshold": threshold, "input_ranges": ranges,
               "input_categories": categories, "meta": meta}
    Path(path).write_text(json.dumps(payload, indent=1))


def load_agent_model(path: Path) -> dict:
    payload = json.loads(Path(path).read_text())
    payload["scorer"] = scorer_from_state(payload["scorer"])
    return payload
