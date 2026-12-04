import io

import pytest

from parking_mcp.demo import SCENARIOS, McpDemoResult, run_all, run_demo


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_is_ok(scenario):
    out = io.StringIO()
    result = run_demo(scenario, out=out)
    assert result.ok, out.getvalue()
    transcript = out.getvalue()
    assert "$ cat confirmed_reservations.txt" in transcript
    if scenario == "reject":
        assert result.lines == []
    else:
        assert len(result.lines) == 1 and result.export_status == "written"


def test_mcp_down_transcript_shows_retries():
    out = io.StringIO()
    result = run_demo("mcp-down", out=out)
    assert result.health_trail.count("degraded") >= 1
    assert "the MCP server is DOWN" in out.getvalue() and "unreachable" in out.getvalue()


def test_result_ok_rules():
    assert not McpDemoResult("approve").ok
    assert not McpDemoResult("reject", final_status="rejected", lines=["x"], notices=["n"]).ok
    assert all(run_all().values())
