from datetime import datetime

import pytest
from pydantic import ValidationError

from parking_mcp.models import PERMANENT_CODES, ErrorCode, WriteResult
from tests.helpers import entry


def test_valid_entry_and_json_arguments():
    args = entry().tool_arguments()
    assert args["reservation_id"] == 7
    assert args["period_start"] == "2030-01-08T09:00:00+01:00"


def test_naive_datetime_rejected():
    with pytest.raises(ValidationError):
        entry(period_start=datetime(2030, 1, 8, 9, 0))


def test_period_must_be_positive():
    with pytest.raises(ValidationError, match="period_end"):
        entry(period_end=entry().period_start)


@pytest.mark.parametrize(
    "changes", [{"reservation_id": 0}, {"name": ""}, {"car_number": ""}, {"extra": "x"}]
)
def test_structural_errors(changes):
    with pytest.raises(ValidationError):
        entry(**changes)


def test_entry_is_frozen_and_result_shape():
    with pytest.raises(ValidationError):
        entry().name = "x"  # type: ignore[misc]
    assert WriteResult(outcome="duplicate", reservation_id=3).model_dump() == {
        "ok": True,
        "outcome": "duplicate",
        "reservation_id": 3,
    }
    assert ErrorCode.INVALID_INPUT in PERMANENT_CODES
    assert ErrorCode.UNREACHABLE not in PERMANENT_CODES
