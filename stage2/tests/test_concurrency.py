"""Races: concurrent decisions, resumes and notice collection on one request."""

import threading

import pytest
from parking_bot.chatbot import create_repository
from parking_bot.db import ReservationAdminRepository, ReservationStateError, ReservationStatus

from parking_admin.models import AdminDecision
from tests.conftest import make_settings
from tests.fakes import FIXED_NOW, book, make_reservation


def _run(workers: int, target) -> None:
    barrier = threading.Barrier(workers)

    def run(index: int) -> None:
        barrier.wait()
        target(index)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


@pytest.mark.timeout(30)
def test_concurrent_conflicting_decisions_apply_exactly_once(tmp_path):
    """16 deciders, each with its own engine (like separate processes) on one file DB."""
    settings = make_settings(tmp_path)
    owner = create_repository(settings, seed=True)
    rid = make_reservation(owner).id
    repos = [create_repository(settings, seed=False) for _ in range(16)]
    applied, replays, conflicts, errors = [], [], [], []

    def decide(index: int) -> None:
        decision = ReservationStatus.APPROVED if index % 2 else ReservationStatus.REJECTED
        try:
            result = ReservationAdminRepository(repos[index].session_factory).decide(
                rid, decision, decided_by=f"w{index}", now=FIXED_NOW
            )
            (applied if result.applied else replays).append(result.record.status)
        except ReservationStateError:
            conflicts.append(index)
        except Exception as exc:  # pragma: no cover - would be a regression
            errors.append(exc)

    try:
        _run(16, decide)
        final = ReservationAdminRepository(owner.session_factory).get(rid)
    finally:
        for repo in [owner, *repos]:
            repo.close()
    assert errors == [] and len(applied) == 1
    assert len(applied) + len(replays) + len(conflicts) == 16
    assert set(replays) <= {final.status} and final.status == applied[0]


@pytest.mark.timeout(30)
def test_concurrent_sync_resumes_once_and_notice_is_delivered_once(hitl_bot, service):
    rid = book(hitl_bot).last_reservation_id
    service.decide(AdminDecision(reservation_id=rid, decision="approve"))
    resumed: list[list[str]] = []
    notices: list[list[str]] = []
    _run(8, lambda i: resumed.append(hitl_bot.sync("t1")))
    assert not hitl_bot.is_waiting("t1")
    history = hitl_bot.graph.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    assert sum("APPROVED" in str(m.content) for m in history) == 1  # resumed exactly once
    _run(4, lambda i: notices.append(hitl_bot.collect_notices("t1")))
    assert sorted(len(n) for n in notices) == [0, 0, 0, 1]
