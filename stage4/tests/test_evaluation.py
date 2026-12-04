from parking_pipeline.evaluation import SCENARIOS, ScenarioResult, render_report, run_evaluation


def test_the_scenario_list():
    names = [name for name, _ in SCENARIOS]
    assert len(names) == len(set(names)) == 14
    assert run_evaluation(["no-such-scenario"]) == []


def test_report_states_mode_and_checks():
    results = [
        ScenarioResult("a", "first", {"one": True}),
        ScenarioResult("b", "second", {"two": False}, ["detail x"]),
    ]
    report = render_report(results, mode="offline")
    assert "Mode: **offline**" in report and "**1/2 scenarios passed.**" in report
    assert "- [ ] two" in report and "- detail: detail x" in report
    assert not ScenarioResult("empty", "no checks").passed


def test_a_crashing_scenario_is_a_failure(monkeypatch):
    from parking_pipeline import evaluation

    def boom():
        raise RuntimeError("x")

    monkeypatch.setattr(evaluation, "SCENARIOS", (("boom", boom),))
    (result,) = evaluation.run_evaluation()
    assert not result.passed and "RuntimeError" in next(iter(result.checks))
