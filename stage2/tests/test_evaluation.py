import importlib.util
from pathlib import Path

from parking_admin.evaluation import (
    SCENARIOS,
    EvalReport,
    ScenarioResult,
    render_markdown,
    run_evaluation,
    scenario_agent_approve,
)


def test_all_offline_scenarios_pass_with_their_checks():
    report = run_evaluation(offline=True)
    assert [r.failed_checks for r in report.results] == [[]] * len(SCENARIOS)
    assert report.passed == len(SCENARIOS) == 8
    ok, total = report.checks
    assert ok == total >= 30
    calls = {r.name: r.admin_llm_calls for r in report.results}
    assert calls["agent: list, propose approve, confirm"] == 5
    assert calls["agent: propose reject, confirm"] == 3
    assert calls["duplicate decision"] == 0  # no LLM on the REST/command path
    approve = report.results[0]
    assert approve.tools == ["list_pending_requests", "list_pending_requests", "propose_decision"]
    assert report.latency(0.5) is not None and report.latency(0.95) >= report.latency(0.5)


def test_failures_are_reported_not_raised():
    def broken(env, rid):
        raise RuntimeError("bug")

    def wrong(env, rid):
        return ScenarioResult("wrong", {"a": True, "b": False})

    report = run_evaluation(offline=True, scenarios=(broken, wrong, scenario_agent_approve))
    assert [r.passed for r in report.results] == [False, False, True]
    assert report.results[0].detail == "error: RuntimeError"
    assert report.results[1].detail == "FAILED: b"


def test_markdown_states_the_mode_checks_and_quantiles():
    result = ScenarioResult("x", {"c1": True}, "d", 0.002, 3, ["list_pending_requests"])
    text = render_markdown(EvalReport(mode="offline", results=[result]))
    assert "Mode: offline (scripted LLMs)" in text and "(1/1 checks)" in text
    assert "| x | pass | 1/1 | 3 | list_pending_requests | 2.0 ms | d |" in text
    assert "LLM calls in total: 3" in text
    assert EvalReport(mode="openai").latency(0.5) is None
    assert "Mode: openai" in render_markdown(EvalReport(mode="openai"))
    assert not ScenarioResult("empty", {}).passed


def test_eval_script_writes_report(tmp_path):
    path = Path(__file__).resolve().parents[1] / "eval" / "run_hitl_eval.py"
    spec = importlib.util.spec_from_file_location("run_hitl_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "report.md"
    assert module.main(["--mode", "offline", "--output", str(output)]) == 0
    assert "8/8 scenarios passed" in output.read_text()
