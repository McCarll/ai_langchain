import io

import pytest

from parking_pipeline.demo import SCENARIOS, run_all, run_pipeline_demo


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_demo_scenario_is_ok(scenario):
    out = io.StringIO()
    result = run_pipeline_demo(scenario, out=out)
    assert result.ok, out.getvalue()
    text = out.getvalue()
    assert "[graph] chat" in text and "$ cat confirmed_reservations.txt" in text


def test_approve_transcript_shows_the_graph_path_and_the_line(tmp_path):
    out = io.StringIO()
    result = run_pipeline_demo("approve", out=out, output_dir=tmp_path)
    text = out.getvalue()
    for node in ("queue_for_admin", "await_admin", "record_reservation"):
        assert f"[graph] {node}" in text
    assert result.lines[0].startswith("John Smith | AB-123-CD | ")
    assert (tmp_path / "confirmed_reservations.txt").read_text().count("\n") == 1


def test_run_all_quietly():
    assert run_all() == dict.fromkeys(SCENARIOS, True)
