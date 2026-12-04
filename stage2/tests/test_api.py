import pytest
from fastapi.testclient import TestClient
from parking_bot.llm import ConfigurationError
from pydantic import SecretStr

from parking_admin.api import create_app
from tests.conftest import API_KEY, make_settings
from tests.fakes import make_reservation


def _url(rid: int, action: str = "decision") -> str:
    return f"/admin/reservations/{rid}/{action}"


def test_auth_required_except_health(service, settings):
    with TestClient(create_app(service, settings, start_worker=False)) as anonymous:
        assert anonymous.get("/health").json() == {"status": "ok", "version": "0.1.0"}
        assert anonymous.get("/admin/reservations/pending").status_code == 401
        assert anonymous.get("/admin/health").status_code == 401
        wrong = anonymous.get("/admin/reservations/pending", headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401 and API_KEY not in wrong.text


def test_health_details_need_the_key_and_show_degraded(client, repository, store, clock):
    rid = make_reservation(repository, store).id
    body = client.get("/admin/health").json()
    assert body["status"] == "ok" and body["pending"] == 1 and body["queued"] == 1
    assert body["notifier"] == "console" and API_KEY not in str(body)
    for _ in range(5):
        store.mark_failed(rid, "down", clock(), max_attempts=5)
    assert client.get("/health").json()["status"] == "degraded"
    assert client.get("/admin/health").json()["failed"] == 1


def test_pending_list_and_single_view(client, repository):
    record = make_reservation(repository)
    (item,) = client.get("/admin/reservations/pending").json()
    assert item["id"] == record.id and item["name"] == "John S." and item["status"] == "pending"
    assert client.get(f"/admin/reservations/{record.id}").json()["car_plate"] == "AB-123-CD"
    assert client.get("/admin/reservations/999").status_code == 404
    assert client.get("/admin/reservations/0").status_code == 422


def test_approve_replay_and_conflict(client, repository):
    rid = make_reservation(repository).id
    approved = client.post(_url(rid), json={"decision": "approve", "reason": "welcome"})
    assert approved.status_code == 200
    assert approved.json()["applied"] is True
    assert approved.json()["reservation"]["status"] == "approved"
    assert approved.json()["reservation"]["decided_by"] == "rest"
    other = make_reservation(repository, plate="CD-5678").id
    labelled = client.post(_url(other), json={"decision": "reject", "decided_by": "anna"})
    assert labelled.json()["reservation"]["decided_by"] == "rest:anna"  # self-reported
    replay = client.post(_url(rid), json={"decision": "approve"})
    assert replay.status_code == 200 and replay.json()["applied"] is False
    conflict = client.post(_url(rid), json={"decision": "reject"})
    assert conflict.status_code == 409 and conflict.json()["detail"] == "reservation is approved"


def test_double_booking_conflict_message(client, repository, admin_repo, clock):
    from parking_bot.db import ReservationStatus

    first = make_reservation(repository)
    admin_repo.decide(first.id, ReservationStatus.APPROVED, decided_by="t", now=clock())
    second = make_reservation(repository, plate="CD-5678")
    with repository.session_factory() as session, session.begin():  # hand-edited data
        from parking_bot.db.models import Reservation

        session.get(Reservation, second.id).space_id = first.space_id
    response = client.post(_url(second.id), json={"decision": "approve"})
    assert response.status_code == 409
    assert response.json()["detail"] == "reservation overlaps an approved booking of the same space"


def test_not_found_expired_and_invalid_bodies(client, repository, clock):
    assert client.post(_url(999), json={"decision": "approve"}).status_code == 404
    rid = make_reservation(repository).id
    assert client.post(_url(rid), json={"decision": "maybe"}).status_code == 422
    assert (
        client.post(_url(rid), json={"decision": "reject", "reason": "x" * 201}).status_code == 422
    )
    clock.advance(days=30)
    gone = client.post(_url(rid), json={"decision": "approve"})
    assert gone.status_code == 410


def test_resend(client, repository, store):
    rid = make_reservation(repository).id
    assert client.post(_url(rid, "resend")).status_code == 202
    assert store.get(rid).status == "queued"
    assert client.post(_url(999, "resend")).status_code == 404
    client.post(_url(rid), json={"decision": "reject"})
    assert client.post(_url(rid, "resend")).status_code == 409


def test_command_reply(client, repository):
    rid = make_reservation(repository).id
    body = client.post("/admin/reply", json={"text": f"reject {rid}, we are full"}).json()
    assert body["applied"] is True and body["intent"]["action"] == "reject"
    assert body["intent"]["reason"] == "we are full"
    assert body["reply"] == f"Request #{rid} rejected." and body["tool_calls"] == []
    assert client.post("/admin/reply", json={"text": ""}).status_code == 422


def test_free_text_reply_goes_to_the_agent_and_needs_confirm(service, settings, repository):
    from parking_admin.admin_agent import AdminAgent
    from parking_admin.offline import ScriptedAdminBrain
    from tests.conftest import _new_service

    smart = _new_service(service, agent=AdminAgent(ScriptedAdminBrain().model()))
    rid = make_reservation(repository).id
    with TestClient(create_app(smart, settings, start_worker=False)) as api:
        api.headers["X-API-Key"] = API_KEY
        body = api.post("/admin/reply", json={"text": "approve the first one"}).json()
        assert body["applied"] is None and body["intent"]["action"] == "agent"
        assert body["tool_calls"] == ["list_pending_requests", "propose_decision"]
        assert body["proposals"][0]["reservation_id"] == rid
        assert api.get(f"/admin/reservations/{rid}").json()["status"] == "pending"
        done = api.post("/admin/reply", json={"text": f"confirm {rid}"}).json()
        assert done["applied"] is True
        assert api.get(f"/admin/reservations/{rid}").json()["decided_by"] == "rest"


def test_openapi_and_startup_requires_key(client, service, tmp_path):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/admin/reservations/{reservation_id}/decision" in paths and "/admin/reply" in paths
    assert client.get("/docs").status_code == 200
    with pytest.raises(ConfigurationError):
        create_app(service, make_settings(tmp_path, admin_api_key=None))
    with pytest.raises(ConfigurationError, match="generate"):
        create_app(service, make_settings(tmp_path, admin_api_key=SecretStr("")))
    for weak in ("short", "change-me-dev-key", "CHANGE-ME-DEV-KEY"):
        with pytest.raises(ConfigurationError, match="too weak"):
            create_app(service, make_settings(tmp_path, admin_api_key=SecretStr(weak)))


def test_lifespan_starts_and_stops_worker(service, settings, repository, store, console):
    make_reservation(repository, store)
    app = create_app(service, settings.model_copy(update={"admin_sweep_interval_s": 0.01}))
    with TestClient(app):
        assert app.state.worker._threads
    assert app.state.worker._threads == []
    assert len(console.sent) == 1  # the worker dispatched the queued request
