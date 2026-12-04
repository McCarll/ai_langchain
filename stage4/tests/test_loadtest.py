import io

import pytest

from parking_pipeline.loadtest import runner
from parking_pipeline.loadtest import scenarios as sc
from parking_pipeline.loadtest.metrics import LatencyStats, Recorder
from parking_pipeline.loadtest.profiles import PROFILES, tiny
from parking_pipeline.loadtest.report import conditions, render_markdown


def test_latency_stats_math():
    stats = LatencyStats([0.001 * i for i in range(1, 101)], errors=25, elapsed_s=2.0)
    assert stats.ok == 100 and stats.count == 125 and stats.error_rate == 0.2
    assert stats.p50_ms == pytest.approx(50) and stats.p95_ms == pytest.approx(95)
    assert stats.p99_ms == pytest.approx(99) and stats.max_ms == pytest.approx(100)
    assert stats.mean_ms == pytest.approx(50.5) and stats.throughput == 50
    empty = LatencyStats()
    assert empty.p50_ms is None and empty.error_rate == 0 and empty.throughput is None
    assert stats.without_warmup(5).ok == 95 and LatencyStats([1.0]).without_warmup(5).ok == 1


def test_recorder_counts_errors_and_times():
    recorder = Recorder()
    with recorder.time("op"):
        pass
    with pytest.raises(ValueError), recorder.time("op"):
        raise ValueError
    recorder.add("other", 0.5)
    series = recorder.finish(4.0)
    assert (series["op"].ok, series["op"].errors) == (1, 1)
    assert series["other"].throughput == 0.25


def test_report_contains_conditions_and_invariants():
    result = sc.ScenarioLoadResult("X1", "demo scenario", {"n": 3})
    result.stats = {"op": LatencyStats([0.01, 0.02], 0, 1.0)}
    result.invariants = {"holds": True, "broken": False}
    result.notes = ["a note"]
    info = conditions(PROFILES["smoke"], seed=7, llm="offline", elapsed_s=1.0)
    assert {"date", "git commit", "python", "profile", "LLM"} <= set(info)
    report = render_markdown([result], info, warnings=["slow"])
    assert "**Result: FAIL**" in report and "- [ ] broken" in report and "- [x] holds" in report
    assert "| X1 | op | 2 | 0 |" in report and "- note: a note" in report and "- slow" in report


def test_latency_warnings():
    slow = sc.ScenarioLoadResult("A1", "t", {}, stats={"ask": LatencyStats([5.0], 0, 1.0)})
    few = sc.ScenarioLoadResult("C1", "t", {}, stats={"mcp_write": LatencyStats([0.1], 0, 10)})
    warnings = runner.latency_warnings([slow, few])
    assert len(warnings) == 2 and "p95" in warnings[0] and "ops/s" in warnings[1]


@pytest.mark.parametrize("scenario_id", ["A1", "A2", "B1", "B2", "B3", "C1", "D1"])
def test_tiny_run_of_each_in_process_scenario(scenario_id, tmp_path):
    (result,) = runner.run_all(tiny(), only=[scenario_id], directory=tmp_path)
    assert result.passed, (result.invariants, result.notes)
    assert all(stats.errors == 0 for stats in result.stats.values())


@pytest.mark.subprocess
@pytest.mark.parametrize("scenario_id", ["C2", "C3"])
def test_tiny_run_with_a_real_mcp_server_process(scenario_id, tmp_path):
    (result,) = runner.run_all(tiny(), only=[scenario_id], directory=tmp_path)
    assert result.passed, (result.invariants, result.notes)


def test_runner_exit_codes(monkeypatch, tmp_path):
    out = io.StringIO()
    assert runner.main(["--only", "Z9"], out=out) == 2
    failing = sc.ScenarioLoadResult("B3", "t", {}, invariants={"x": False})
    monkeypatch.setitem(runner.RUNNERS, "B3", lambda p, d, s: failing)
    assert runner.main(["--only", "B3", "--out", str(tmp_path / "r.md")], out=out) == 1
    assert (tmp_path / "r.md").read_text().startswith("# Stage 4 load")
    crashing = {"B3": lambda p, d, s: 1 / 0}
    monkeypatch.setattr(runner, "RUNNERS", crashing)
    (result,) = runner.run_all(tiny(), only=["B3"], directory=tmp_path)
    assert not result.passed and "ZeroDivisionError" in next(iter(result.invariants))


def test_profiles_are_bounded():
    smoke, default = PROFILES["smoke"], PROFILES["default"]
    assert smoke.d1_customers < default.d1_customers
    assert smoke.as_dict()["name"] == "smoke"
    assert set(runner.RUNNERS) == set(sc.SCENARIO_IDS)
