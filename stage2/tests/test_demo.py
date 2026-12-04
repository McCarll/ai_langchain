import io
from datetime import timedelta

import pytest

from parking_admin.demo import DemoClock, demo_settings, run_demo
from parking_admin.offline import ScriptedAdminBrain, ScriptedBrain, ScriptedChatModel


@pytest.mark.parametrize(
    ("scenario", "status", "text", "llm_calls"),
    [
        ("approve", "approved", "APPROVED", 5),  # list (2 calls) + list/propose/answer (3)
        ("reject", "rejected", 'Reason: "we are full that day"', 3),
        ("timeout", "approved", "has not responded yet", 0),  # explicit command only
    ],
)
def test_offline_scenarios(scenario, status, text, llm_calls):
    out = io.StringIO()
    result = run_demo(scenario, offline=True, out=out)
    assert result.ok and result.final_status == status
    assert result.admin_requests == 1 and result.admin_llm_calls == llm_calls
    transcript = out.getvalue()
    assert text in transcript and "[ADMIN CONSOLE]" in transcript
    assert "AB-123-CD" in transcript and "<CAR_PLATE>" not in transcript
    if llm_calls:
        assert "NOT recorded yet" in transcript and "tools: list_pending_requests" in transcript


def test_online_mode_with_an_injected_model():
    """The non-offline path, driven by a scripted model instead of OpenAI."""
    settings = demo_settings(offline=True)
    clock = DemoClock(settings.timezone)
    start = clock().replace(hour=9, minute=0, second=0, microsecond=0) + timedelta(days=1)
    brain = ScriptedBrain(start)
    admin = ScriptedAdminBrain()
    turns = {  # map the online wording onto the scripted extractions
        "I'd like to book a parking space": brain.turns[0],
        "My name is John Smith": brain.turns[1],
        f"Car AB-123-CD, on {start:%A %d %B %Y} from 09:00 to 17:00": brain.turns[2],
        "yes": "yes",
    }

    def structured(schema, messages):
        text = messages[-1].content
        messages = [*messages[:-1], type(messages[-1])(content=turns.get(text, text))]
        return brain.structured(schema, messages)

    # one model for both agents, as with OpenAI: tool calls for the admin agent
    model = ScriptedChatModel(respond=admin.respond, structured=structured)
    result = run_demo("approve", offline=False, out=io.StringIO(), settings=settings,
                      llm_factory=lambda s: model)  # fmt: skip
    assert result.ok and result.admin_llm_calls == 5


def test_incomplete_booking_is_reported(monkeypatch):
    monkeypatch.setattr(ScriptedBrain, "structured", lambda self, schema, messages: schema())
    out = io.StringIO()
    result = run_demo("approve", offline=True, out=out)
    assert not result.ok and result.reservation_id is None
    assert "nothing to escalate" in out.getvalue()


def test_demo_settings_offline_are_hermetic():
    settings = demo_settings(offline=True)
    assert settings.database_url == "sqlite://" and settings.guardrails_backend == "regex"
    assert settings.admin_decision_timeout_s == 60
