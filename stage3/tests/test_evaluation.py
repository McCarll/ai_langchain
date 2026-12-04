import subprocess
import sys
from pathlib import Path

from parking_mcp.evaluation import (
    EvalReport,
    ScenarioResult,
    render_markdown,
    run_evaluation,
    scenario_approve_writes_one_line,
)

STAGE3 = Path(__file__).resolve().parents[1]


def test_all_scenarios_pass_offline():
    report = run_evaluation(offline=True)
    assert report.passed == len(report.results) == 13, [
        (r.name, r.failed_checks) for r in report.results if not r.passed
    ]
    markdown = render_markdown(report)
    assert "**Mode: offline (scripted LLMs)**" in markdown
    assert "13/13 scenarios passed" in markdown and "lines/s" in markdown


def test_crashing_scenario_is_reported_not_raised():
    def broken(offline, workdir):
        raise RuntimeError("boom")

    report = run_evaluation(scenarios=(broken, scenario_approve_writes_one_line))
    assert [r.passed for r in report.results] == [False, True]
    assert report.results[0].detail == "error: RuntimeError"
    assert report.latency(0.5) is not None


def test_empty_report_renders():
    report = EvalReport(mode="openai", results=[ScenarioResult("x", {"a": False})])
    markdown = render_markdown(report)
    assert "openai (real LLM)" in markdown and "n/a" in markdown and "FAIL" in markdown


def test_eval_script_stdout():
    proc = subprocess.run(
        [sys.executable, "eval/run_mcp_eval.py", "--mode", "offline", "--stdout"],
        cwd=STAGE3,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "# Stage 3 evaluation report" in proc.stdout
