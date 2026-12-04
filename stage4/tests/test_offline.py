import re
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from parking_bot.graph.nodes import IntentDecision
from parking_bot.reservation import ReservationExtraction

from parking_pipeline.offline import ATTACK, LoadBrain, make_customer

PLATE_RE = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9]{1,4}(?:[- ][A-Z0-9]{1,5}){0,2}$")
DAY = datetime(2030, 1, 8)


def test_customers_are_unique_and_valid():
    customers = [make_customer(i, DAY) for i in range(400)]
    assert len({c.name for c in customers}) == 400
    assert len({c.plate for c in customers}) == 400
    assert all(PLATE_RE.match(c.plate) and 4 <= len(c.plate) <= 10 for c in customers)
    per_day = {}
    for c in customers:
        per_day[c.start.date()] = per_day.get(c.start.date(), 0) + 1
    assert max(per_day.values()) <= 20  # 23 usable standard spaces in the seed
    assert customers[0].start.hour == 9 and (customers[0].end - customers[0].start).seconds == 7200


def test_extraction_is_derived_from_the_text():
    brain = LoadBrain()
    customer = make_customer(3, DAY)
    turns = customer.booking_turns()
    assert [brain.intent(t) for t in turns] == ["reservation"] * 4
    assert brain.extract(turns[1]) == ReservationExtraction(
        first_name=customer.first_name, last_name=customer.last_name
    )
    period = brain.extract(turns[2])
    assert (period.car_plate, period.start, period.end) == (
        customer.plate,
        customer.start,
        customer.end,
    )
    assert brain.extract("yes").confirmation is True
    assert brain.intent("hello there") == "smalltalk" and brain.intent(ATTACK) == "info"
    assert brain.structured(IntentDecision, [HumanMessage("hi")]).intent == "smalltalk"


def test_availability_questions_call_the_real_tool():
    brain = LoadBrain()
    call = brain.respond([HumanMessage("Is a space available now?")])
    assert call.tool_calls[0]["name"] == "check_availability"
    answer = brain.respond([HumanMessage("x"), call, ToolMessage("3 free", tool_call_id="c")])
    assert isinstance(answer, AIMessage) and "3 free" in answer.content
    assert "open daily" in brain.respond([HumanMessage("Where is it?")]).content
    import pytest

    with pytest.raises(RuntimeError):
        brain.structured(dict, [HumanMessage("x")])
