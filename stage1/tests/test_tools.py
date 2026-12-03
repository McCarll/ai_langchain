from datetime import datetime, timedelta

import pytest

from parking_bot.db import NewReservation, SpaceType
from parking_bot.tools import build_tools
from tests.conftest import FIXED_NOW


@pytest.fixture
def tools(repository, clock):
    return {t.name: t for t in build_tools(repository, clock)}


def _book(repository, start, end, space_type=SpaceType.EV, thread="someone-else"):
    return repository.create_reservation(
        NewReservation("Anna", "Secret", "NB-4821", start, end, space_type), thread
    )


def test_tool_names_and_descriptions(tools):
    assert set(tools) == {
        "get_prices",
        "get_working_hours",
        "check_availability",
        "estimate_parking_price",
        "get_my_reservations",
    }
    assert all(t.description for t in tools.values())
    # the thread id is injected from the run config, the LLM cannot pass one
    assert tools["get_my_reservations"].tool_call_schema.model_json_schema()["properties"] == {}


def test_get_prices_and_hours(tools):
    prices = tools["get_prices"].invoke({})
    assert "standard: 3.50 EUR per started hour, max 28.00 EUR" in prices
    hours = tools["get_working_hours"].invoke({})
    assert "Sunday: 08:00-21:00" in hours
    assert "Right now (Mon 2030-01-07 10:00) the car park is open." in hours


def test_check_availability_returns_counts_without_personal_data(tools, repository):
    _book(repository, FIXED_NOW.replace(day=8, hour=9), FIXED_NOW.replace(day=8, hour=17))
    result = tools["check_availability"].invoke(
        {"start": "2030-01-08T10:00", "end": "2030-01-08T12:00", "space_type": "ev"}
    )
    assert result.startswith("Window checked: Tue 2030-01-08 10:00 to Tue 2030-01-08 12:00")
    assert result.endswith("ev: 3 free.")
    assert "Anna" not in result and "NB-4821" not in result


def test_check_availability_without_arguments_uses_injected_clock(repository):
    """'right now' is computed in code: now (to the minute) .. now + window."""
    now = datetime(2030, 1, 7, 10, 17, 42)
    tool = {t.name: t for t in build_tools(repository, lambda: now)}["check_availability"]
    _book(repository, datetime(2030, 1, 7, 10, 30), datetime(2030, 1, 7, 12, 0))
    _book(repository, datetime(2030, 1, 7, 11, 30), datetime(2030, 1, 7, 12, 0))  # outside
    result = tool.invoke({"space_type": "ev"})
    assert result == (
        "Window checked: Mon 2030-01-07 10:17 to Mon 2030-01-07 11:17 (starting now). "
        "Car park is open at the window start. ev: 3 free."
    )
    # same answer however often it is asked: no LLM-chosen window
    assert tool.invoke({"space_type": "ev"}) == result
    custom = {
        t.name: t
        for t in build_tools(repository, lambda: now, availability_window=timedelta(hours=2))
    }["check_availability"]
    assert "to Mon 2030-01-07 12:17" in custom.invoke({})


def test_check_availability_for_a_day_uses_opening_hours(tools):
    result = tools["check_availability"].invoke({"date": "2030-01-13", "space_type": "ev"})
    assert "Sun 2030-01-13 08:00 to Sun 2030-01-13 21:00 (opening hours of that day)" in result


def test_check_availability_clamps_a_started_window_to_now(tools):
    result = tools["check_availability"].invoke(
        {"start": "2030-01-07T08:00", "end": "2030-01-07T12:00"}
    )
    assert result.startswith("Window checked: Mon 2030-01-07 10:00 to Mon 2030-01-07 12:00")
    assert "already started: counted from now" in result


def test_check_availability_reports_when_closed(repository):
    night = datetime(2030, 1, 7, 23, 30)
    tool = {t.name: t for t in build_tools(repository, lambda: night)}["check_availability"]
    assert "Car park is closed at the window start" in tool.invoke({})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({"start": "tomorrow", "end": "2030-01-08T12:00"}, "Invalid datetime"),
        ({"start": "2030-01-08T12:00", "end": "2030-01-08T10:00"}, "end must be after"),
        ({"start": "2020-01-01T10:00", "end": "2020-01-01T12:00"}, "in the past"),
        ({"date": "next friday"}, "Invalid date"),
        ({"start": "2030-01-08T10:00", "end": "2030-01-08T12:00", "space_type": "vip"}, "Unknown"),
    ],
)
def test_check_availability_reports_input_errors(tools, args, error):
    result = tools["check_availability"].invoke(args)
    assert result.startswith("Error") and error in result


def test_estimate_parking_price(tools):
    result = tools["estimate_parking_price"].invoke(
        {"start": "2030-01-08T09:00", "end": "2030-01-08T12:30", "space_type": "ev"}
    )
    assert result == (
        "Estimated price for a ev space from Tue 2030-01-08 09:00 to Tue 2030-01-08 12:30: "
        "18.00 EUR."
    )
    bad = tools["estimate_parking_price"].invoke({"start": "x", "end": "y"})
    assert bad.startswith("Error")


def test_estimate_parking_price_flags_unbookable_periods(tools):
    past = tools["estimate_parking_price"].invoke(
        {"start": "2030-01-06T09:00", "end": "2030-01-06T10:00"}
    )
    assert "start is in the past" in past
    night = tools["estimate_parking_price"].invoke(
        {"start": "2030-01-08T09:00", "end": "2030-01-08T23:30"}
    )
    assert "end is outside opening hours" in night
    too_long = tools["estimate_parking_price"].invoke(
        {"start": "2030-01-08T09:00", "end": "2030-02-08T09:00"}
    )
    assert too_long.startswith("Error") and "at most 14 days" in too_long


def test_get_my_reservations_is_scoped_to_the_conversation(tools, repository):
    _book(repository, datetime(2030, 1, 8, 9), datetime(2030, 1, 8, 10), thread="other")
    mine = _book(
        repository, datetime(2030, 1, 9, 9), datetime(2030, 1, 9, 10), SpaceType.STANDARD, "me"
    )

    def call(thread):
        config = {"configurable": {"thread_id": thread}} if thread else {}
        message = tools["get_my_reservations"].invoke(
            {"type": "tool_call", "id": "1", "name": "get_my_reservations", "args": {}}, config
        )
        return message.content

    result = call("me")
    assert f"#{mine.id}: standard space" in result and "PENDING" in result
    assert result.count("\n- #") == 1
    assert call("nobody") == "No reservations were made in this conversation."
    assert call(None) == "No reservations were made in this conversation."
