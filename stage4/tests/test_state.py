import json
from datetime import datetime

from parking_pipeline.recording import RecordingOutcome
from parking_pipeline.state import (
    DECISIONS,
    RECORDING_STATUSES,
    STATUS_DEFERRED,
    STATUS_FINAL,
    STATUS_RECORDED,
    PipelineState,
)


def test_state_is_json_serialisable():
    recording = RecordingOutcome("written", 7, "inline", wrote=True).to_state(
        datetime(2030, 1, 7, 10, 0)
    )
    state: PipelineState = {"decision": "approved", "recording": recording, "escalated_id": 7}
    assert json.loads(json.dumps(state)) == state
    assert recording == {
        "status": "written",
        "reservation_id": 7,
        "via": "inline",
        "wrote": True,
        "error_code": None,
        "at": "2030-01-07T10:00:00",
    }


def test_status_sets_are_consistent():
    assert STATUS_RECORDED <= STATUS_FINAL <= set(RECORDING_STATUSES)
    assert set(RECORDING_STATUSES) >= STATUS_DEFERRED
    assert not STATUS_DEFERRED & STATUS_FINAL
    assert set(STATUS_FINAL | STATUS_DEFERRED) == set(RECORDING_STATUSES)
    assert DECISIONS == ("approved", "rejected", "timeout", "detached")


def test_pipeline_state_extends_the_hitl_state():
    from typing import get_type_hints

    hints = get_type_hints(PipelineState, include_extras=True)
    assert {"decision", "recording"} <= set(hints)
    assert {"messages", "escalated_id", "awaiting_admin", "last_reservation_id"} <= set(hints)
    assert not PipelineState.__total__  # every key optional: old checkpoints still load
