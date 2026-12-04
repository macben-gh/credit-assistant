from credit_assistant import design


def test_peas_complete():
    assert design.peas_table().element.tolist() == ["Performance", "Environment", "Actuators", "Sensors"]


def test_task_environment_expected_classification():
    t = design.task_environment_table().set_index("property").classification.to_dict()
    assert t["Observable"] == "Partially observable"
    assert t["Deterministic"] == "Stochastic"
    assert t["Episodic"] == "Episodic" and t["Static"] == "Static" and t["Agents"] == "Single-agent"
