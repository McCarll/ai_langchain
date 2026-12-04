"""Privileged admin repository: decision transitions, idempotency, notification CAS."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from parking_bot.db import (
    NewReservation,
    ReservationAdminRepository,
    ReservationExpiredError,
    ReservationNotFoundError,
    ReservationStateError,
    ReservationStatus,
    SpaceType,
)

NOW = datetime(2030, 1, 7, 10, 0)
START = datetime(2030, 1, 8, 9, 0)
APPROVED, REJECTED = ReservationStatus.APPROVED, ReservationStatus.REJECTED


@pytest.fixture
def admin_repo(repository) -> ReservationAdminRepository:
    return ReservationAdminRepository(repository.session_factory)


def _book(repository, thread="t1", plate="AB-1234", space_type=SpaceType.STANDARD, now=NOW):
    request = NewReservation("John", "Smith", plate, START, START + timedelta(hours=8), space_type)
    return repository.create_reservation(request, thread, now=now)


def test_decide_approve_records_who_when_and_why(repository, admin_repo):
    record = _book(repository)
    result = admin_repo.decide(record.id, APPROVED, decided_by="rest", reason="ok", now=NOW)
    assert result.applied
    assert result.record.status == "approved"
    assert (result.record.decided_by, result.record.reason) == ("rest", "ok")
    assert result.record.decided_at == NOW
    assert admin_repo.get(record.id) == result.record


def test_same_decision_is_an_idempotent_replay(repository, admin_repo):
    record = _book(repository)
    admin_repo.decide(record.id, REJECTED, decided_by="a", reason="full", now=NOW)
    replay = admin_repo.decide(record.id, REJECTED, decided_by="b", now=NOW + timedelta(1))
    assert not replay.applied
    assert replay.record.decided_by == "a" and replay.record.reason == "full"


def test_conflicting_decision_raises_state_error(repository, admin_repo):
    record = _book(repository)
    admin_repo.decide(record.id, APPROVED, decided_by="a", now=NOW)
    with pytest.raises(ReservationStateError) as info:
        admin_repo.decide(record.id, REJECTED, decided_by="b", now=NOW)
    assert info.value.current == "approved"


def test_decide_validates_input_and_existence(repository, admin_repo):
    record = _book(repository)
    with pytest.raises(ValueError, match="approved or rejected"):
        admin_repo.decide(record.id, ReservationStatus.CANCELLED, decided_by="a", now=NOW)
    with pytest.raises(ReservationNotFoundError):
        admin_repo.decide(9999, APPROVED, decided_by="a", now=NOW)
    assert admin_repo.get(9999) is None


def test_approving_an_ended_reservation_is_refused(repository, admin_repo):
    record = _book(repository)
    with pytest.raises(ReservationExpiredError):
        admin_repo.decide(record.id, APPROVED, decided_by="a", now=START + timedelta(days=1))
    # rejecting a stale request is still fine (frees nothing, but closes it)
    late = admin_repo.decide(record.id, REJECTED, decided_by="a", now=START + timedelta(days=1))
    assert late.applied


def test_overlapping_approval_is_a_conflict(repository, admin_repo):
    first = _book(repository, thread="a")
    admin_repo.decide(first.id, APPROVED, decided_by="a", now=NOW)
    second = _book(repository, thread="b", plate="CD-5678")
    with repository.session_factory() as session, session.begin():  # hand-edited data
        from parking_bot.db.models import Reservation

        session.get(Reservation, second.id).space_id = first.space_id
    with pytest.raises(ReservationStateError, match="overlaps an approved booking") as info:
        admin_repo.decide(second.id, APPROVED, decided_by="a", now=NOW)
    assert info.value.current == ReservationStateError.CONFLICT
    assert ReservationStateError("approved").describe() == "is approved"


def test_list_by_status_is_oldest_first_and_long_values_are_truncated(repository, admin_repo):
    older = _book(repository, plate="AA-1111", now=NOW - timedelta(minutes=5))
    newer = _book(repository, plate="BB-2222", now=NOW)
    assert [r.id for r in admin_repo.list_by_status()] == [older.id, newer.id]
    result = admin_repo.decide(newer.id, REJECTED, decided_by="x" * 99, reason="r" * 999, now=NOW)
    assert len(result.record.decided_by or "") == 64 and len(result.record.reason or "") == 255
    assert [r.id for r in admin_repo.list_by_status(REJECTED)] == [newer.id]


def test_mark_user_notified_is_compare_and_set(repository, admin_repo):
    record = _book(repository)
    assert not admin_repo.mark_user_notified(record.id, NOW)  # not decided yet
    admin_repo.decide(record.id, APPROVED, decided_by="a", now=NOW)
    assert admin_repo.mark_user_notified(record.id, NOW)
    assert not admin_repo.mark_user_notified(record.id, NOW)
    assert admin_repo.get(record.id).user_notified_at == NOW


def test_unnotified_decisions_are_isolated_per_thread(repository, admin_repo):
    mine = _book(repository, thread="mine")
    other = _book(repository, thread="other", plate="CD-5678")
    for record in (mine, other):
        admin_repo.decide(record.id, REJECTED, decided_by="a", now=NOW)
    assert [r.id for r in admin_repo.list_unnotified_decided_for_thread("mine")] == [mine.id]
    admin_repo.mark_user_notified(mine.id, NOW)
    assert admin_repo.list_unnotified_decided_for_thread("mine") == []
    assert [r.id for r in admin_repo.list_unnotified_decided_for_thread("other")] == [other.id]
