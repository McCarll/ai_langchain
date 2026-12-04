from parking_admin.admin_agent_tools import build_admin_tools
from tests.fakes import FIXED_NOW, make_reservation


def _tools(service):
    return {t.name: t for t in build_admin_tools(service, decided_by="tester")}


def test_list_and_get_return_minimised_json(service, repository):
    record = make_reservation(repository)
    tools = _tools(service)
    (item,) = tools["list_pending_requests"].invoke({})
    assert item["id"] == record.id and item["name"] == "John S." and "Smith" not in str(item)
    found = tools["get_reservation_request"].invoke({"reservation_id": record.id})
    assert found["ok"] and found["reservation"]["car_plate"] == "AB-123-CD"
    missing = tools["get_reservation_request"].invoke({"reservation_id": 999})
    assert missing == {"ok": False, "error": "reservation 999 not found"}


def test_record_decision_calls_service_and_maps_errors(service, repository, admin_repo, clock):
    record = make_reservation(repository)
    tools = _tools(service)
    decide = tools["record_decision"]
    ok = decide.invoke({"reservation_id": record.id, "decision": "reject", "reason": "full"})
    assert ok == {"ok": True, "applied": True, "status": "rejected"}
    assert admin_repo.get(record.id).decided_by == "tester"
    assert decide.invoke({"reservation_id": record.id, "decision": "reject"})["applied"] is False
    conflict = decide.invoke({"reservation_id": record.id, "decision": "approve"})
    assert conflict == {"ok": False, "error": f"reservation {record.id} is rejected"}
    assert decide.invoke({"reservation_id": 999, "decision": "approve"})["ok"] is False
    old = make_reservation(repository, plate="OL-0001", now=FIXED_NOW)
    clock.advance(days=30)
    expired = decide.invoke({"reservation_id": old.id, "decision": "approve"})
    assert expired == {"ok": False, "error": f"reservation {old.id} has already ended"}
