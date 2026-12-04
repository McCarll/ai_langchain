"""A customer chat *process* for ``test_cross_process.py`` (run with ``python -m``).

    python -m tests.chat_process book <workdir>     # book; exits while waiting
    python -m tests.chat_process notices <workdir>  # a restarted chat collects notices

Uses the real file database and the SQLite checkpointer (``create_checkpointer``),
the scripted offline LLM and hashing embeddings; prints one JSON line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from parking_bot.chatbot import close_checkpointer, create_checkpointer
from parking_bot.config import DEFAULT_DATA_DIR
from parking_bot.guardrails import Guardrails, RegexPIIDetector
from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase

from parking_admin.chatbot import build_hitl_chatbot
from parking_admin.config import AdminSettings
from parking_admin.demo import DemoClock, _booking_start
from parking_admin.offline import ScriptedBrain

THREAD = "customer-1"


def settings_for(workdir: Path) -> AdminSettings:
    return AdminSettings(
        _env_file=None,  # type: ignore[call-arg]
        openai_api_key=None,
        embedding_provider="hashing",
        guardrails_backend="regex",
        database_url=f"sqlite:///{workdir / 'parking.db'}",
        checkpoint_db_path=str(workdir / "checkpoints.db"),
        seed_demo_reservations=False,
    )


def main(action: str, workdir: Path) -> dict:
    settings = settings_for(workdir)
    clock = DemoClock(settings.timezone)
    brain = ScriptedBrain(_booking_start(clock()))
    knowledge_base = KnowledgeBase(InMemoryBackend(HashingEmbeddings(dim=256)))
    ingest_directory(knowledge_base, DEFAULT_DATA_DIR / "static")
    checkpointer = create_checkpointer(settings, persistent=True)
    bot = build_hitl_chatbot(
        settings,
        llm=brain.model(),
        knowledge_base=knowledge_base,
        guardrails=Guardrails(RegexPIIDetector(), allow_list=settings.pii_allow_list),
        checkpointer=checkpointer,
        clock=clock,
    )
    try:
        if action == "book":
            reply = None
            for text in brain.turns:
                reply = bot.ask(text, THREAD)
            assert reply is not None
            return {"rid": reply.last_reservation_id, "waiting": bot.is_waiting(THREAD)}
        waiting_before = bot.is_waiting(THREAD)
        notices = bot.collect_notices(THREAD)
        return {
            "waiting_before": waiting_before,
            "notices": notices,
            "again": bot.collect_notices(THREAD),
            "waiting_after": bot.is_waiting(THREAD),
        }
    finally:
        bot.close()
        close_checkpointer(checkpointer)


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], Path(sys.argv[2]))))
