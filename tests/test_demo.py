"""The demonstration runs offline from the saved model files, without training."""
import io
from contextlib import redirect_stdout

import pytest

import config
from credit_assistant import demo

pytestmark = pytest.mark.skipif(not (config.MODELS / "agent_model.json").exists(),
                                reason="run python run_all.py first to create models/")


def run(argv, monkeypatch, tmp_path, stdin=None):
    monkeypatch.setattr(demo, "__name__", "demo")
    if stdin is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    buf = io.StringIO()
    with redirect_stdout(buf):
        demo.main(argv + ["--log", str(tmp_path / "audit.jsonl")])
    return buf.getvalue()


def test_three_prepared_applicants(monkeypatch, tmp_path):
    out = run([], monkeypatch, tmp_path)
    assert "no training" in out
    assert out.count("Prepared applicant") == 3 and "APPROVE" in out and "Counterfactual" in out


def test_live_edit_and_interactive(monkeypatch, tmp_path):
    out = run(["--case", "clear_approval", "--edit", "credit_amount=99999"], monkeypatch, tmp_path)
    assert "outside the training range" in out
    out = run(["--interactive", "--case", "clear_approval"], monkeypatch, tmp_path, stdin="\n" * 20)
    assert "Decision:" in out
