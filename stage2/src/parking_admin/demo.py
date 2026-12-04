"""Single-process end-to-end demo of the human-in-the-loop flow.

user books (agent 1) -> request queued -> worker dispatches it to the console notifier
-> administrator talks to the admin agent (agent 2: LLM tool calls prepare the
decision, the administrator confirms it) -> decision stored -> user is told.

``offline=True`` uses scripted LLMs (they emit real tool calls), hashing embeddings
and regex guardrails (no key, no network); otherwise the configured OpenAI model
drives both agents. By default everything lives in memory (SQLite ``sqlite://`` +
``InMemorySaver``); the evaluation can pass a file database and checkpointer.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, TextIO

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from parking_bot.db import (
    ParkingRepository,
    ReservationAdminRepository,
    create_db_engine,
    create_session_factory,
    init_db,
)
from parking_bot.guardrails import Guardrails, RegexPIIDetector, create_guardrails
from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.reservation import make_clock
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase

from parking_admin.admin_agent import AdminAgent
from parking_admin.chatbot import HitlChatbot, build_hitl_chatbot
from parking_admin.config import AdminSettings
from parking_admin.notifier import ConsoleNotifier
from parking_admin.offline import ScriptedAdminBrain, ScriptedBrain
from parking_admin.service import AdminService
from parking_admin.store import EscalationStore

Scenario = Literal["approve", "reject", "timeout"]
SCENARIOS: tuple[Scenario, ...] = ("approve", "reject", "timeout")
THREAD_ID = "demo"
DEMO_PLATE = "AB-123-CD"
#: what the administrator types in each scenario; ``{rid}`` = the request id.
#: Free text goes to the LLM agent (tool calls), "confirm/approve <id>" are commands.
ADMIN_SCRIPT: dict[Scenario, tuple[str, ...]] = {
    "approve": ("what is waiting for me?", "approve the first one", "confirm {rid}"),
    "reject": ("reject it, we are full that day", "confirm {rid}"),
    "timeout": ("approve {rid}",),  # a late, explicit decision is still delivered
}
REJECT_REASON = "we are full that day"


class DemoClock:
    """Real local time that the timeout scenario can fast-forward."""

    def __init__(self, timezone: str) -> None:
        self._real = make_clock(timezone)
        self.offset = timedelta()

    def __call__(self) -> datetime:
        return self._real() + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += timedelta(seconds=seconds)


@dataclass
class DemoResult:
    scenario: Scenario
    reservation_id: int | None = None
    final_status: str | None = None
    notices: list[str] = field(default_factory=list)
    admin_requests: int = 0
    admin_llm_calls: int = 0

    @property
    def ok(self) -> bool:
        expected = "rejected" if self.scenario == "reject" else "approved"
        agent_used = self.scenario == "timeout" or self.admin_llm_calls > 0
        return self.final_status == expected and len(self.notices) == 1 and agent_used


def demo_settings(offline: bool) -> AdminSettings:
    overrides: dict[str, Any] = {
        "database_url": "sqlite://",
        "embedding_provider": "hashing",
        "admin_decision_timeout_s": 60,
        "admin_reminder_after_s": 30,
        "admin_auto_reject_after_s": 0,
    }
    if offline:
        return AdminSettings(_env_file=None, guardrails_backend="regex", **overrides)  # type: ignore[call-arg]
    return AdminSettings(**overrides)


def _booking_start(now: datetime) -> datetime:
    """Tomorrow 09:00 (inside opening hours every day of the week)."""
    return datetime.combine(now.date() + timedelta(days=1), datetime.min.time()).replace(hour=9)


def _user_turns(start: datetime, offline_brain: ScriptedBrain | None) -> tuple[str, ...]:
    if offline_brain is not None:
        return offline_brain.turns
    return (
        "I'd like to book a parking space",
        "My name is John Smith",
        f"Car {DEMO_PLATE}, on {start:%A %d %B %Y} from 09:00 to 17:00",
        "yes",
    )


@dataclass
class DemoEnv:
    """All in-memory components of the demo, wired like the real two processes."""

    settings: AdminSettings
    clock: DemoClock
    start: datetime
    brain: ScriptedBrain | None
    service: AdminService
    agent: AdminAgent
    bot: HitlChatbot
    admin_repo: ReservationAdminRepository
    closers: list[Callable[[], None]]
    #: rebuilds the chat side on the same database (a restarted chat process)
    rebuild_bot: Callable[[BaseCheckpointSaver], HitlChatbot] | None = None
    #: set when the evaluation uses a SQLite checkpoint file
    checkpoint_path: Path | None = None
    close_checkpointer: Callable[[], None] = lambda: None

    def close(self) -> None:
        while self.closers:
            self.closers.pop()()


def build_demo_env(
    settings: AdminSettings,
    *,
    offline: bool,
    out: TextIO,
    llm_factory: Callable[[AdminSettings], BaseChatModel] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> DemoEnv:
    clock = DemoClock(settings.timezone)
    start = _booking_start(clock())
    brain = ScriptedBrain(start, plate=DEMO_PLATE) if offline else None
    if brain is not None:
        llm: BaseChatModel = brain.model()
        admin_llm: BaseChatModel = ScriptedAdminBrain().model()
    else:
        from parking_bot.llm import create_chat_model

        llm = admin_llm = (llm_factory or create_chat_model)(settings)
    engine = create_db_engine(settings.database_url)
    init_db(engine, settings.seed_sql_path)
    EscalationStore.ensure_schema(engine)
    repository = ParkingRepository(create_session_factory(engine))
    store = EscalationStore(repository.session_factory)
    admin_repo = ReservationAdminRepository(repository.session_factory)
    knowledge_base = KnowledgeBase(InMemoryBackend(HashingEmbeddings(dim=256)))
    ingest_directory(knowledge_base, settings.static_docs_dir)
    guardrails = (
        Guardrails(RegexPIIDetector(), allow_list=settings.pii_allow_list)
        if offline
        else create_guardrails(settings, llm)
    )
    agent = AdminAgent(admin_llm, max_rounds=settings.admin_agent_max_rounds)
    service = AdminService(
        admin_repo=admin_repo,
        repo=repository,
        store=store,
        notifier=ConsoleNotifier(out),
        agent=agent,
        settings=settings,
        clock=clock,
    )

    def make_bot(saver: BaseCheckpointSaver) -> HitlChatbot:
        return build_hitl_chatbot(
            settings,
            llm=llm,
            knowledge_base=knowledge_base,
            repository=repository,
            guardrails=guardrails,
            checkpointer=saver,
            clock=clock,
            store=store,
            admin_repo=admin_repo,
        )

    bot = make_bot(checkpointer or InMemorySaver())
    env = DemoEnv(settings, clock, start, brain, service, agent, bot, admin_repo, [engine.dispose])

    def close_bot() -> None:  # the current bot (the evaluation may replace it)
        env.bot.close()

    env.closers.append(close_bot)
    env.rebuild_bot = make_bot
    return env


def admin_script(scenario: Scenario, rid: int) -> list[str]:
    return [text.format(rid=rid) for text in ADMIN_SCRIPT[scenario]]


def run_demo(
    scenario: Scenario = "approve",
    *,
    offline: bool = True,
    out: TextIO | None = None,
    settings: AdminSettings | None = None,
    llm_factory: Callable[[AdminSettings], BaseChatModel] | None = None,
) -> DemoResult:
    out = out or sys.stdout
    env = build_demo_env(
        settings or demo_settings(offline), offline=offline, out=out, llm_factory=llm_factory
    )
    result = DemoResult(scenario)

    def say(text: str) -> None:
        print(text, file=out, flush=True)

    def show_notices() -> list[str]:
        notices = env.bot.collect_notices(THREAD_ID)
        for notice in notices:
            say(f"bot> [notice] {notice}")
        return notices

    try:
        say(f"=== HITL demo: scenario '{scenario}' ({'offline' if offline else 'OpenAI'}) ===")
        for text in _user_turns(env.start, env.brain):
            say(f"you> {text}")
            reply = env.bot.ask(text, THREAD_ID)
            say(f"bot> {reply.text}")
            if reply.awaiting_admin:
                result.reservation_id = reply.last_reservation_id
                say(f"     [waiting for the administrator: request #{reply.last_reservation_id}]")
        rid = result.reservation_id
        if rid is None:
            say("The booking was not completed; nothing to escalate.")
            return result

        say("--- worker: dispatching queued requests ---")
        result.admin_requests = env.service.dispatch_queued()
        question = "any news on my booking status?"
        say(f"you> {question}")
        say(f"bot> {env.bot.ask(question, THREAD_ID).text}")
        if scenario == "timeout":
            timeout = env.settings.admin_decision_timeout_s
            say(f"--- {timeout} s pass without an answer from the administrator ---")
            env.clock.advance(timeout + 1)
            env.service.sweep()
            show_notices()

        for admin_text in admin_script(scenario, rid):
            say(f"admin> {admin_text}")
            calls_before = env.agent.llm_calls
            answer = env.service.handle_admin_text(admin_text, sender="console", source="console")
            for line in answer.reply.splitlines():
                say(f"[admin agent] {line}")
            if answer.tool_calls:
                calls = env.agent.llm_calls - calls_before
                say(f"     [LLM calls: {calls}; tools: {', '.join(answer.tool_calls)}]")
            result.notices += show_notices()
        record = env.admin_repo.get(rid)
        result.final_status = record.status if record else None
        result.admin_llm_calls = env.agent.llm_calls
        say(f"=== final status of request #{rid}: {result.final_status} ===")
        return result
    finally:
        env.close()
