from datetime import datetime

import pytest
from pydantic import ValidationError

from parking_admin.models import AdminDecision, AdminIntent, DecisionBody, ReplyBody
from parking_admin.service import to_view
from tests.fakes import FIXED_NOW, make_reservation


def test_admin_decision_validation():
    assert AdminDecision(reservation_id=1, decision="approve").source == "rest"
    with pytest.raises(ValidationError):
        AdminDecision(reservation_id=1, decision="approve", reason="x" * 201)
    with pytest.raises(ValidationError):
        AdminDecision(reservation_id=1, decision="maybe")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DecisionBody(decision="approve", decided_by="")
    with pytest.raises(ValidationError):
        ReplyBody(text="")


def test_intent_defaults():
    intent = AdminIntent(action="list")
    assert intent.reservation_id is None and intent.note is None


def test_reservation_view_hides_last_name(repository):
    record = make_reservation(repository)
    view = to_view(record, datetime(2030, 1, 7, 10, 5))
    assert view.name == "John S." and "Smith" not in view.model_dump_json()
    assert view.age_s == 300 and view.status == "pending" and not view.notified
    assert to_view(record, FIXED_NOW, full_name=True).name == "John Smith"
