import json
import logging

import pytest
from langgraph.errors import GraphInterrupt

from parking_pipeline.timing import (
    JsonFormatter,
    NodeTimings,
    configure_logging,
    log_event,
    percentile,
    thread_hash,
    timed_node,
)


def test_nearest_rank_percentiles():
    values = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 95) == 5.0
    assert percentile(values, 0) == 1.0
    assert percentile(range(1, 101), 99) == 99
    assert percentile([], 50) is None


def test_timed_node_keeps_state_and_config_and_records():
    timings = NodeTimings()
    seen = {}

    def node(state, config):
        seen["config"] = config
        return {"x": state["x"] + 1}

    wrapped = timed_node("my_node", timings, node)
    assert wrapped.__name__ == "my_node"
    assert wrapped({"x": 1}, {"configurable": {"thread_id": "t"}}) == {"x": 2}
    assert seen["config"]["configurable"]["thread_id"] == "t"
    snapshot = timings.snapshot()["my_node"]
    assert snapshot["count"] == 1 and snapshot["p50_ms"] is not None


def test_interrupts_are_not_recorded_and_errors_propagate():
    timings = NodeTimings()

    def pause(state, config):
        raise GraphInterrupt(())

    with pytest.raises(GraphInterrupt):
        timed_node("pause", timings, pause)({}, {})
    assert timings.snapshot() == {}


def test_counters_listeners_and_reset():
    timings = NodeTimings()
    events = []
    timings.add_listener(lambda event, fields: events.append(event))
    timings.add_listener(lambda event, fields: 1 / 0)  # a broken listener is isolated
    timings.count("deferred", rid=3)
    timings.record("chat", 0.01)
    assert timings.counters() == {"deferred": 1}
    assert events == ["deferred", "node"]
    assert timings.samples("chat") == [10.0]
    timings.reset()
    assert timings.counters() == {} and timings.snapshot() == {}


def test_thread_hash_is_stable_and_short():
    assert thread_hash("abc") == thread_hash("abc") != thread_hash("abd")
    assert len(thread_hash("abc")) == 8 and "abc" not in thread_hash("abc")


def test_log_event_allow_list_and_json_format(caplog):
    with caplog.at_level(logging.INFO, logger="parking_pipeline.graph"):
        log_event("recorded", rid=7, status="written", name="John Smith", thread="ab12cd34")
    record = caplog.records[-1]
    assert record.getMessage() == "event=recorded rid=7 status=written thread=ab12cd34"
    data = json.loads(JsonFormatter().format(record))
    assert data["event"] == "recorded" and data["rid"] == 7
    assert "John" not in json.dumps(data)
    plain = logging.LogRecord("x", logging.WARNING, __file__, 1, "hello %s", ("w",), None)
    assert json.loads(JsonFormatter().format(plain))["message"] == "hello w"


def test_configure_logging_switches_formatter():
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging(json_logs=True, level=logging.WARNING)
        assert isinstance(root.handlers[0].formatter, JsonFormatter)
        assert logging.getLogger("parking_pipeline").level == logging.INFO
        configure_logging(json_logs=False)
        assert not isinstance(root.handlers[0].formatter, JsonFormatter)
    finally:
        root.handlers[:], _ = saved[0], root.setLevel(saved[1])
