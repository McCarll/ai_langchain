"""Offline test doubles (``ScriptedChatModel`` itself ships in ``parking_admin.offline``)."""

from __future__ import annotations

from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, ToolMessage
from parking_bot.graph.nodes import IntentDecision
from parking_bot.reservation import ReservationExtraction

from parking_admin.offline import ScriptedChatModel, last_human

FIXED_NOW = datetime(2030, 1, 7, 10, 0)  # Monday
START = datetime(2030, 1, 8, 9, 0)
END = datetime(2030, 1, 8, 17, 0)
PLATE = "AB-123-CD"
BOOKING_TURNS = ("I'd like to book a space", "John Smith", "car AB-123-CD, tomorrow 9 to 17", "yes")


class FakeBrain:
    """Maps user messages to intents / extractions / answers (stage 1 schemas)."""

    def __init__(self) -> None:
        self.intents: dict[str, str] = dict.fromkeys(BOOKING_TURNS, "reservation")
        self.extractions: dict[str, ReservationExtraction] = {
            "John Smith": ReservationExtraction(first_name="John", last_name="Smith"),
            "car AB-123-CD, tomorrow 9 to 17": ReservationExtraction(
                car_plate=PLATE, start=START, end=END
            ),
            "yes": ReservationExtraction(confirmation=True),
        }
        self.answers: dict[str, str] = {}

    def structured(self, schema, messages):
        text = last_human(messages)
        if schema is IntentDecision:
            return IntentDecision(intent=self.intents.get(text, "info"))  # type: ignore[arg-type]
        if schema is ReservationExtraction:
            return self.extractions.get(text, ReservationExtraction())
        raise AssertionError(schema)

    def respond(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=f"Based on live data: {messages[-1].content}")
        return AIMessage(content=self.answers.get(last_human(messages), "Opening hours 06-23."))

    def add_booking(self, suffix: str, *, plate: str, start: datetime = START, hours: int = 8):
        """Script another complete booking: turns '<suffix> book', '<suffix> details', 'yes'."""
        book, details = f"{suffix} book a space", f"{suffix} details"
        self.intents.update({book: "reservation", details: "reservation"})
        self.extractions[details] = ReservationExtraction(
            first_name="John",
            last_name="Smith",
            car_plate=plate,
            start=start,
            end=start + timedelta(hours=hours),
        )
        return (book, details, "yes")


def make_llm(brain: FakeBrain) -> ScriptedChatModel:
    return ScriptedChatModel(
        respond=lambda messages: brain.respond(messages),  # noqa: PLW0108
        structured=lambda schema, messages: brain.structured(schema, messages),  # noqa: PLW0108
        calls=[],
    )


class FakeClock:
    def __init__(self, now: datetime = FIXED_NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


def make_reservation(
    repository,
    store=None,
    *,
    thread: str = "t1",
    plate: str = PLATE,
    start: datetime = START,
    hours: int = 8,
    now: datetime = FIXED_NOW,
    space_type: str = "standard",
):
    """A pending reservation as stage 1 stores it (optionally queued for the admin)."""
    from parking_bot.db import NewReservation, SpaceType

    request = NewReservation(
        "John", "Smith", plate, start, start + timedelta(hours=hours), SpaceType(space_type)
    )
    record = repository.create_reservation(request, thread, now=now)
    if store is not None:
        store.enqueue(record.id, thread, now)
    return record


def book(bot, thread: str = "t1"):
    """Run the scripted booking conversation; returns the reply to the final "yes"."""
    reply = None
    for text in BOOKING_TURNS:
        reply = bot.ask(text, thread)
    return reply


TELEGRAM_TOKEN = "123456:TEST-TOKEN-never-logged"
ADMIN_CHAT = 4242


class FakeTelegram:
    """``httpx.MockTransport`` handler emulating the Bot API (records every request)."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.updates: list[list[dict]] = []
        self.fail_with: int | None = None
        self.next_message_id = 100

    def handler(self, request):
        import json

        import httpx

        method = request.url.path.rsplit("/", 1)[-1]
        payload = json.loads(request.content or b"{}")
        self.requests.append((method, payload))
        if self.fail_with is not None:
            return httpx.Response(self.fail_with, json={"ok": False})
        if method == "getUpdates":
            return httpx.Response(
                200, json={"ok": True, "result": self.updates.pop(0) if self.updates else []}
            )
        if method == "sendMessage":
            self.next_message_id += 1
            return httpx.Response(
                200, json={"ok": True, "result": {"message_id": self.next_message_id}}
            )
        return httpx.Response(200, json={"ok": True, "result": True})

    def client(self):
        import httpx

        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def sent(self, method: str) -> list[dict]:
        return [payload for name, payload in self.requests if name == method]


def callback_update(update_id: int, data: str, *, chat: int = ADMIN_CHAT) -> dict:
    return {
        "update_id": update_id,
        "callback_query": {
            "id": f"cb{update_id}",
            "from": {"id": chat},
            "message": {"message_id": 1, "chat": {"id": chat}},
            "data": data,
        },
    }


def text_update(update_id: int, text: str, *, chat: int = ADMIN_CHAT) -> dict:
    return {
        "update_id": update_id,
        "message": {"message_id": 5, "chat": {"id": chat}, "from": {"id": chat}, "text": text},
    }
