from datetime import datetime, timedelta

import pytest

from parking_bot.db import NewReservation, SpaceType
from parking_bot.reservation import (
    ReservationDraft,
    ReservationExtraction,
    ReservationValidator,
    local_time_problem,
    make_clock,
    to_local_naive,
)
from tests.conftest import FIXED_NOW

TUESDAY_9 = datetime(2030, 1, 8, 9, 0)


def _draft(**overrides) -> ReservationDraft:
    data = {
        "first_name": "john",
        "last_name": "smith",
        "car_plate": " ab-1234 ",
        "start": TUESDAY_9,
        "end": TUESDAY_9 + timedelta(hours=8),
    } | overrides
    return ReservationDraft(**data)


@pytest.fixture
def validator(repository, clock):
    return ReservationValidator(repository, clock, max_days=14)


def _issue_fields(issues):
    return {f for issue in issues for f in issue.fields}


def test_draft_normalises_and_tracks_missing_fields():
    draft = ReservationDraft(first_name="  anna ", car_plate="kr 58213")
    assert draft.first_name == "Anna"
    assert draft.car_plate == "KR 58213"
    assert draft.missing_fields() == ["last_name", "start", "end"]
    assert not draft.is_complete and not draft.is_empty
    assert ReservationDraft().is_empty
    assert ReservationDraft(last_name="McDonald").last_name == "McDonald"
    assert ReservationDraft(last_name="O'NEIL").last_name == "O'Neil"


def test_draft_merge_without_and_state_roundtrip():
    draft = ReservationDraft().merge({"first_name": "Ann", "space_type": "ev"})
    assert draft.space_type is SpaceType.EV
    cleared = _draft().without({"start", "end", "space_type"})
    assert cleared.start is None and cleared.end is None
    restored = ReservationDraft.model_validate(_draft().to_state())
    assert restored == _draft()
    assert isinstance(restored.to_new_reservation(), NewReservation)
    with pytest.raises(ValueError):
        ReservationDraft().to_new_reservation()


def test_extraction_field_updates_ignore_empty_values():
    extraction = ReservationExtraction(first_name="Ann", last_name="", confirmation=True)
    assert extraction.field_updates() == {"first_name": "Ann"}


def test_valid_draft_passes(validator):
    assert validator.validate(_draft()) == []


@pytest.mark.parametrize(
    ("overrides", "fields"),
    [
        ({"car_plate": "12345"}, {"car_plate"}),  # no letters
        ({"car_plate": "TOO-LONG-PLATE1"}, {"car_plate"}),
        ({"first_name": "J0hn"}, {"first_name"}),
        ({"start": FIXED_NOW - timedelta(hours=1)}, {"start"}),  # in the past
        ({"start": datetime(2030, 1, 8, 4, 0)}, {"start"}),  # before opening
        ({"end": datetime(2030, 1, 8, 23, 30)}, {"end"}),  # after closing (Tue 23:00)
        ({"end": TUESDAY_9 - timedelta(hours=1)}, {"end"}),
        ({"end": TUESDAY_9 + timedelta(days=20)}, {"end"}),  # longer than 14 days
        ({"end": TUESDAY_9 + timedelta(minutes=10)}, {"end"}),  # shorter than 30 minutes
        ({"start": datetime(2030, 3, 31, 2, 30)}, {"start"}),  # skipped by the DST switch
    ],
)
def test_invalid_fields_are_reported(validator, overrides, fields):
    assert _issue_fields(validator.validate(_draft(**overrides))) == fields


def test_no_availability_clears_the_period(validator, repository):
    for i in range(3):
        repository.create_reservation(
            NewReservation(
                "A",
                "B",
                f"XY-{i}111",
                TUESDAY_9,
                TUESDAY_9 + timedelta(hours=8),
                SpaceType.DISABLED,
            ),
            f"t{i}",
        )
    issues = validator.validate(_draft(space_type=SpaceType.DISABLED))
    assert _issue_fields(issues) == {"start", "end"}
    assert "no disabled space is free" in issues[0].message


def test_partial_draft_validates_only_present_fields(validator):
    assert validator.validate(ReservationDraft(first_name="Ann")) == []


def test_time_helpers():
    aware = datetime.fromisoformat("2030-01-08T08:00:00+00:00")
    assert to_local_naive(aware, "Europe/Berlin") == datetime(2030, 1, 8, 9, 0)
    assert to_local_naive(datetime(2030, 1, 8, 9, 0, 33), "UTC").second == 0
    now = make_clock("UTC")()
    assert now.tzinfo is None and now.microsecond == 0


def test_minimum_duration_is_configurable(repository, clock):
    short = _draft(end=TUESDAY_9 + timedelta(minutes=10))
    lenient = ReservationValidator(repository, clock, min_minutes=5)
    assert lenient.validate(short) == []
    issues = ReservationValidator(repository, clock).validate(short)
    assert "at least 30 minutes" in issues[0].message


def test_local_time_problem_detects_dst_transitions():
    assert local_time_problem(datetime(2030, 3, 31, 2, 30), "Europe/Berlin") == "nonexistent"
    assert local_time_problem(datetime(2030, 10, 27, 2, 30), "Europe/Berlin") == "ambiguous"
    assert local_time_problem(datetime(2030, 10, 27, 9, 0), "Europe/Berlin") is None
    assert local_time_problem(datetime(2030, 3, 31, 2, 30), "UTC") is None


def test_thread_limit_check(repository, clock):
    validator = ReservationValidator(repository, clock, max_active_per_thread=1)
    assert not validator.limit_reached("t")
    assert not validator.limit_reached(None)
    repository.create_reservation(_draft().to_new_reservation(), "t")
    assert validator.limit_reached("t")
    assert not ReservationValidator(repository, clock).limit_reached("t")  # no limit set
