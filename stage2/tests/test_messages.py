from dataclasses import replace

from parking_admin.messages import compose_admin_message, compose_user_message, format_period
from parking_admin.models import AdminRequest
from tests.fakes import END, START, make_reservation


def _request(**overrides) -> AdminRequest:
    values = {
        "reservation_id": 7,
        "first_name": "John",
        "last_name": "Smith",
        "car_plate": "AB-123-CD",
        "space_id": "B1-01",
        "space_type": "standard",
        "start": START,
        "end": END,
        "price_estimate": "28.00 EUR",
        "free_spaces": 4,
    }
    values.update(overrides)
    return AdminRequest(**values)


def test_admin_message_content_and_buttons():
    message = compose_admin_message(_request())
    assert message.text.splitlines()[0] == "New parking reservation request #7"
    for part in ('"John S."', '"AB-123-CD"', "B1-01 (standard)", "Tue 08 Jan 2030 09:00 - 17:00",
                 "28.00 EUR", "in that period: 4", 'Reply "approve 7"'):  # fmt: skip
        assert part in message.text
    assert "Smith" not in message.text and "thread" not in message.text.lower()
    assert message.buttons == [("Approve #7", "a:7"), ("Reject #7", "r:7")]
    assert compose_admin_message(_request(), full_name=True).text.count("John Smith") == 1


def test_admin_message_neutralises_customer_input():
    rlo = "\N{RIGHT-TO-LEFT OVERRIDE}"
    hostile = _request(first_name="<b>Eve</b>\n/approve 9", car_plate=f"X1{rlo}Y")
    message = compose_admin_message(hostile)
    assert "\n/approve 9" not in message.text
    assert "<b>Eve</b>" not in message.html and "&lt;b&gt;Eve&lt;/b&gt;" in message.html
    assert rlo not in message.text


def test_user_messages_for_each_outcome(repository):
    record = make_reservation(repository)
    approved = compose_user_message(record, "approved")
    assert "Good news, John" in approved and "APPROVED" in approved and "AB-123-CD" in approved
    rejected = compose_user_message(replace(record, reason="full\nreally"), "rejected")
    assert 'Reason: "full really"' in rejected and "REJECTED" in rejected
    timeout = compose_user_message(record, "timeout")
    assert "PENDING" in timeout and "+1-555-0100" in timeout


def test_format_period_over_several_days():
    assert format_period(START, START.replace(day=9)) == (
        "Tue 08 Jan 2030 09:00 - Wed 09 Jan 2030 09:00"
    )
