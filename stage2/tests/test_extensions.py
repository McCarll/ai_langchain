"""The extension hook of ``AdminService`` (stage 3 plugs its exporter in here)."""

from __future__ import annotations

import pytest
from parking_bot.db import DecisionResult, ReservationRecord, ReservationStateError

from parking_admin.extensions import AdminExtension
from parking_admin.models import AdminDecision
from parking_admin.worker import Worker
from tests.fakes import make_reservation


class RecordingExtension:
    """Records hook calls; ``fail=True`` raises with customer-like data in the text."""

    name = "recording"

    def __init__(self, *, fail: bool = False, degraded: bool = False) -> None:
        self.fail = fail
        self.degraded = degraded
        self.decisions: list[tuple[int, str, bool]] = []
        self.ticks = 0

    def on_decision(self, record: ReservationRecord, result: DecisionResult) -> None:
        if self.fail:
            raise RuntimeError("John Smith AB-123-CD")  # must never be logged verbatim
        self.decisions.append((record.id, record.status, result.applied))

    def tick(self) -> None:
        self.ticks += 1
        if self.fail:
            raise RuntimeError("secret detail")

    def health(self) -> dict:
        if self.fail:
            raise RuntimeError("health failed")
        return {"degraded": self.degraded, "queued": 0}


def _approve(rid: int) -> AdminDecision:
    return AdminDecision(reservation_id=rid, decision="approve", decided_by="t", source="rest")


def test_protocol_is_runtime_checkable():
    assert isinstance(RecordingExtension(), AdminExtension)


def test_hook_runs_after_commit_for_applied_and_replayed_decisions(service, repository, store):
    ext = RecordingExtension()
    service.extensions.append(ext)
    rid = make_reservation(repository, store).id
    assert service.decide(_approve(rid)).applied
    assert not service.decide(_approve(rid)).applied  # replay
    assert ext.decisions == [(rid, "approved", True), (rid, "approved", False)]


def test_hook_not_called_when_the_decision_is_refused(service, repository, store):
    ext = RecordingExtension()
    service.extensions.append(ext)
    rid = make_reservation(repository, store).id
    service.decide(_approve(rid))
    with pytest.raises(ReservationStateError):
        service.decide(
            AdminDecision(reservation_id=rid, decision="reject", decided_by="t", source="rest")
        )
    assert len(ext.decisions) == 1


def test_failing_hook_never_breaks_the_decision(service, repository, store, admin_repo, caplog):
    service.extensions.append(RecordingExtension(fail=True))
    rid = make_reservation(repository, store).id
    result = service.decide(_approve(rid))
    assert result.applied and admin_repo.get(rid).status == "approved"
    assert "Extension recording failed" in caplog.text
    assert "John Smith" not in caplog.text and "AB-123-CD" not in caplog.text


def test_worker_round_ticks_extensions_and_survives_errors(service, caplog):
    good, bad = RecordingExtension(), RecordingExtension(fail=True)
    service.extensions += [bad, good]
    Worker(service, interval_s=1).run_once()
    assert good.ticks == 1 and bad.ticks == 1
    assert "secret detail" not in caplog.text and "Extension recording tick failed" in caplog.text


def test_degraded_extension_degrades_health(service):
    service.extensions.append(RecordingExtension(degraded=True))
    assert service.health()["status"] == "degraded"
    assert service.health_details()["extensions"] == {"recording": {"degraded": True, "queued": 0}}


def test_extension_health_errors_count_as_degraded(service):
    service.extensions.append(RecordingExtension(fail=True))
    assert service.health()["status"] == "degraded"
    assert service.health_details()["extensions"]["recording"]["error"] == "RuntimeError"


def test_without_extensions_behaviour_is_unchanged(service, repository, store):
    rid = make_reservation(repository, store).id
    assert service.extensions == []
    assert service.decide(_approve(rid)).applied
    assert service.health()["status"] == "ok"
    assert "extensions" not in service.health_details()
    service.tick_extensions()  # no-op
