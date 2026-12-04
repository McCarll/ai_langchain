import pytest
from fastapi.testclient import TestClient

from parking_mcp.wiring import create_admin_app
from tests.conftest import ADMIN_KEY
from tests.helpers import approve, reserve


@pytest.fixture
def client(service, exporter, settings):
    app = create_admin_app(service, exporter, settings, start_worker=False)
    with TestClient(app) as test_client:
        test_client.headers["X-API-Key"] = ADMIN_KEY
        yield test_client


def test_exports_need_the_admin_key(client):
    assert client.get("/admin/exports", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/admin/exports/1/retry", headers={"X-API-Key": ""}).status_code == 401


def test_list_exports_without_personal_data(client, service, repository, exporter):
    rid = reserve(repository).id
    approve(service, rid)
    service.tick_extensions()
    (row,) = client.get("/admin/exports").json()
    assert row["reservation_id"] == rid and row["status"] == "written"
    assert row["outcome"] == "written" and row["writer"] == "mcp"
    assert "John" not in str(row) and "AB-123-CD" not in str(row)


def test_retry_endpoint(client, service, repository, exporter, server):
    server.down = True
    rid = reserve(repository).id
    approve(service, rid)
    for _ in range(3):
        service.tick_extensions()
        service.clock.advance(seconds=9)
    assert exporter.store.get(rid).status == "failed"
    health = client.get("/admin/health").json()
    assert health["status"] == "degraded"
    assert health["extensions"]["mcp_export"]["failed"] == 1
    server.down = False
    assert client.post(f"/admin/exports/{rid}/retry").status_code == 202
    service.tick_extensions()
    assert exporter.store.get(rid).status == "written"
    assert client.post(f"/admin/exports/{rid}/retry").status_code == 409
    assert client.post("/admin/exports/999/retry").status_code == 404
    assert client.get("/health").json()["status"] == "ok"
