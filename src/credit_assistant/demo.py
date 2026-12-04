"""Demonstration: screen prepared or live-edited applicants with the saved agent.

No training happens here: the model is loaded from models/agent_model.json and the
three prepared applicants from models/demo_applicants.json. Works offline.

Examples (from the repository root):
    python src/credit_assistant/demo.py                       # the three prepared applicants
    python src/credit_assistant/demo.py --case borderline --edit duration=12 credit_amount=2500
    python src/credit_assistant/demo.py --interactive         # type an applicant attribute by attribute
    python src/credit_assistant/demo.py --model no_protected  # the ablation agent
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import config  # noqa: E402
from credit_assistant import persistence  # noqa: E402
from credit_assistant.agent import ScreeningAgent  # noqa: E402
from credit_assistant.data import CATEGORICAL, CODEBOOK, FEATURES, NUMERICAL  # noqa: E402

CASES = ("clear_approval", "borderline", "rejection_with_counterfactual")


def parse_edit(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in FEATURES:
            raise SystemExit(f"unknown attribute {k!r}; choose from {', '.join(FEATURES)}")
        out[k] = int(v) if k in NUMERICAL and v.lstrip("-").isdigit() else v
    return out


def ask(base: dict) -> dict:
    app = dict(base)
    print("Press Enter to keep the value shown in brackets.")
    for a in FEATURES:
        hint = "" if a in NUMERICAL else "  codes: " + ", ".join(f"{c}={l}" for c, l in CODEBOOK[a].items())
        v = input(f"{a} [{app[a]}]{hint}\n> ").strip()
        if v:
            app[a] = int(v) if a in NUMERICAL and v.lstrip("-").isdigit() else v
    return app


def show(title: str, app: dict, d) -> None:
    print("=" * 78)
    print(title)
    print("-" * 78)
    print("Application: " + ", ".join(f"{a}={app[a]}" for a in FEATURES))
    print(f"Decision:    {d.decision}   (proposed: {d.proposed_outcome}; audit id {d.audit_id})")
    if d.p_bad is not None:
        print(f"Risk score:  {d.p_bad:.4f}   threshold {d.threshold:.2f}")
    fired = [f"{t['rule']}->{t['conclusion']}" for t in d.fired_rules]
    print("Rules fired: " + (", ".join(fired) if fired else "none"))
    if d.validation_errors:
        print("Validation:  " + "; ".join(d.validation_errors))
    print("Explanation: " + d.explanation)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="all_attributes", choices=("all_attributes", "no_protected"))
    ap.add_argument("--case", choices=CASES, help="start from one prepared applicant")
    ap.add_argument("--edit", nargs="*", metavar="ATTR=VALUE", help="change attributes before screening")
    ap.add_argument("--interactive", action="store_true", help="enter or edit an applicant field by field")
    ap.add_argument("--log", default=str(config.LOGS / "audit_demo.jsonl"))
    args = ap.parse_args(argv)

    payload = persistence.load_agent_model(config.MODELS / f"agent_model_{args.model}.json")
    agent = ScreeningAgent.from_saved(payload, audit_path=Path(args.log))
    cases = json.loads((config.MODELS / "demo_applicants.json").read_text())
    print(f"Loaded {payload['meta']['model_id']} (threshold {payload['threshold']:.2f}) from models/ - no training.")

    if args.case or args.edit or args.interactive:
        base = cases[args.case or "borderline"]["application"]
        app = dict(base); app.update(parse_edit(args.edit))
        if args.interactive:
            app = ask(app)
        show(f"Live applicant (based on '{args.case or 'borderline'}')", app, agent.screen(app))
        return
    for name in CASES:
        app = cases[name]["application"]
        show(f"Prepared applicant: {name.replace('_', ' ')} (validation row {cases[name]['source_row']})",
             app, agent.screen(app))


if __name__ == "__main__":
    main()
