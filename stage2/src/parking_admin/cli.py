"""Command-line interface of stage 2.

parking-admin init-db                          # create/upgrade + seed the shared database
parking-admin serve [--host H] [--port P]     # admin REST API + worker (notifier)
parking-admin chat [--thread-id ID] [--debug]  # customer chat that waits for the admin
parking-admin pending                          # list requests waiting for a decision
parking-admin decide ID approve|reject [--reason TEXT]
parking-admin demo [--offline] [--scenario approve|reject|timeout]
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import threading
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TextIO

from parking_bot.db import ReservationExpiredError, ReservationNotFoundError, ReservationStateError
from parking_bot.llm import ConfigurationError

from parking_admin.config import AdminSettings, get_admin_settings

if TYPE_CHECKING:
    from parking_admin.chatbot import HitlChatbot, HitlReply
    from parking_admin.service import AdminService

logger = logging.getLogger("parking_admin.cli")


def _close_all(closers: list[Callable[[], None]]) -> None:
    while closers:
        closers.pop()()


# ---------------------------------------------------------------------- init-db
def cmd_init_db(settings: AdminSettings, *, out: TextIO) -> int:
    """Schema, additive migration and seed of the shared database (idempotent).

    Run once before the long-running services (compose ``db-init``); every service
    also does it on start, and that is safe when several start at the same time.
    """
    from parking_bot.chatbot import create_repository

    from parking_admin.chatbot import engine_of
    from parking_admin.store import EscalationStore

    repository = create_repository(settings)
    try:
        EscalationStore.ensure_schema(engine_of(repository))
    finally:
        repository.close()
    print(f"Database ready: {settings.database_url.split('///')[-1]}", file=out)
    return 0


# ------------------------------------------------------------------------ serve
def cmd_serve(settings: AdminSettings, *, host: str | None, port: int | None) -> int:
    import uvicorn

    from parking_admin.api import create_app, require_api_key
    from parking_admin.notifier.telegram import TelegramNotifier
    from parking_admin.service import create_admin_service

    require_api_key(settings)  # fail before opening the database / notifier
    service, closers = create_admin_service(settings)
    try:
        notifier = service.notifier
        inbound = notifier if isinstance(notifier, TelegramNotifier) else None
        app = create_app(service, settings, inbound=inbound)
        uvicorn.run(app, host=host or settings.admin_api_host, port=port or settings.admin_api_port)
    finally:
        _close_all(closers)
    return 0


# ------------------------------------------------------------------------- chat
class NoticePoller:
    """Prints administrator decisions for the active conversation as they arrive."""

    def __init__(self, bot: HitlChatbot, interval_s: float, out: TextIO) -> None:
        self.bot = bot
        self.interval_s = interval_s
        self.out = out
        self.thread_id: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="notice-poller", daemon=True)

    def poll_once(self) -> list[str]:
        if self.thread_id is None:
            return []
        notices = self.bot.collect_notices(self.thread_id)
        for notice in notices:
            print(f"\n[admin] {notice}", file=self.out, flush=True)
        return notices

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.poll_once()
            except Exception:
                logger.exception("Notice polling failed")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(5)


def with_waiting_hint(
    ask: Callable[[str, str], HitlReply], poller: NoticePoller
) -> Callable[[str, str], HitlReply]:
    def wrapped(message: str, thread_id: str) -> HitlReply:
        poller.thread_id = thread_id
        reply = ask(message, thread_id)
        if reply.awaiting_admin:
            hint = f"\n     [waiting for the administrator: request #{reply.last_reservation_id}]"
            reply = dataclasses.replace(reply, text=reply.text + hint)
        return reply

    return wrapped


def cmd_chat(
    settings: AdminSettings,
    *,
    thread_id: str | None,
    debug: bool,
    persist: bool,
    read: Callable[[str], str] = input,
    out: TextIO | None = None,
) -> int:
    from parking_bot.chatbot import close_checkpointer, create_checkpointer
    from parking_bot.cli import run_repl
    from parking_bot.llm import create_chat_model, create_embeddings
    from parking_bot.vectorstore import create_knowledge_base

    from parking_admin.chatbot import build_hitl_chatbot

    out = out or sys.stdout
    llm = create_chat_model(settings)  # fail fast on a missing key
    knowledge_base = create_knowledge_base(settings, create_embeddings(settings))
    checkpointer = create_checkpointer(settings, persistent=persist)
    try:
        bot = build_hitl_chatbot(
            settings, llm=llm, knowledge_base=knowledge_base, checkpointer=checkpointer
        )
        poller = NoticePoller(bot, settings.admin_notice_poll_s, out)
        active_thread = thread_id or uuid.uuid4().hex[:12]
        # A resumed conversation gets decisions made while the REPL was closed at once.
        poller.thread_id = active_thread
        poller.start()
        try:
            return run_repl(
                with_waiting_hint(bot.ask, poller),
                thread_id=active_thread,
                debug=debug,
                read=read,
                out=out,
            )
        finally:
            poller.stop()
            bot.close()
    finally:
        close_checkpointer(checkpointer)


# ------------------------------------------------------------- pending / decide
def _console_service(
    settings: AdminSettings, out: TextIO
) -> tuple[AdminService, list[Callable[[], None]]]:
    from parking_admin.notifier import ConsoleNotifier
    from parking_admin.service import create_admin_service

    # The CLI talks to the database directly: no LLM, decisions are explicit.
    cli_settings = settings.model_copy(update={"admin_llm_enabled": False})
    return create_admin_service(cli_settings, notifier=ConsoleNotifier(out))


def cmd_pending(settings: AdminSettings, *, out: TextIO) -> int:
    service, closers = _console_service(settings, out)
    try:
        views = service.pending()
        if not views:
            print("No requests are waiting for a decision.", file=out)
        for v in views:
            print(
                f"#{v.id}  {v.name:<14} {v.car_plate:<12} {v.space_id:<6} "
                f"{v.start:%Y-%m-%d %H:%M} - {v.end:%Y-%m-%d %H:%M}  waiting {v.age_s or 0}s",
                file=out,
            )
    finally:
        _close_all(closers)
    return 0


def cmd_decide(
    settings: AdminSettings,
    *,
    reservation_id: int,
    decision: str,
    reason: str | None,
    out: TextIO,
    err: TextIO,
) -> int:
    from parking_admin.models import AdminDecision

    service, closers = _console_service(settings, out)
    try:
        result = service.decide(
            AdminDecision(
                reservation_id=reservation_id,
                decision="approve" if decision == "approve" else "reject",
                reason=reason,
                decided_by="cli",
                source="cli",
            )
        )
    except (ReservationNotFoundError, ReservationStateError, ReservationExpiredError) as exc:
        print(f"Not recorded: {exc}", file=err)
        return 1
    finally:
        _close_all(closers)
    note = "" if result.applied else " (already recorded earlier)"
    print(f"Request #{reservation_id} is {result.record.status}{note}.", file=out)
    return 0


# ------------------------------------------------------------------------- demo
def cmd_demo(settings: AdminSettings | None, *, offline: bool, scenario: str, out: TextIO) -> int:
    from parking_admin.demo import SCENARIOS, demo_settings, run_demo

    chosen = next(s for s in SCENARIOS if s == scenario)  # argparse limits the choices
    demo = demo_settings(offline) if settings is None else settings
    result = run_demo(chosen, offline=offline, out=out, settings=demo)
    return 0 if result.ok else 1


# ----------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parking-admin", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create/upgrade and seed the shared database")

    serve = sub.add_parser("serve", help="admin REST API + notification worker")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)

    chat = sub.add_parser("chat", help="customer chat with administrator approval")
    chat.add_argument("--thread-id", help="resume an existing conversation")
    chat.add_argument("--debug", action="store_true", help="show intent, docs and guardrails")
    chat.add_argument("--no-persist", action="store_true", help="keep conversations in memory")

    sub.add_parser("pending", help="list requests waiting for a decision")

    decide = sub.add_parser("decide", help="approve or reject a request")
    decide.add_argument("reservation_id", type=int)
    decide.add_argument("decision", choices=["approve", "reject"])
    decide.add_argument("--reason", help="shown to the customer (max 200 characters)")

    demo = sub.add_parser("demo", help="single-process end-to-end demo")
    demo.add_argument("--offline", action="store_true", help="scripted LLM, no API key needed")
    demo.add_argument("--scenario", choices=["approve", "reject", "timeout"], default="approve")
    return parser


def main(
    argv: Sequence[str] | None = None,
    settings: AdminSettings | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)
    out, err = out or sys.stdout, err or sys.stderr
    try:
        if args.command == "demo":
            return cmd_demo(settings, offline=args.offline, scenario=args.scenario, out=out)
        return _run_command(args, settings or get_admin_settings(), out=out, err=err)
    except (ConfigurationError, ValueError) as exc:  # pydantic ValidationError is a ValueError
        print(f"Configuration error: {exc}", file=err)
        return 2


def _run_command(
    args: argparse.Namespace, settings: AdminSettings, *, out: TextIO, err: TextIO
) -> int:
    if args.command == "init-db":
        return cmd_init_db(settings, out=out)
    if args.command == "serve":
        return cmd_serve(settings, host=args.host, port=args.port)
    if args.command == "chat":
        return cmd_chat(
            settings,
            thread_id=args.thread_id,
            debug=args.debug,
            persist=not args.no_persist,
            out=out,
        )
    if args.command == "pending":
        return cmd_pending(settings, out=out)
    return cmd_decide(
        settings,
        reservation_id=args.reservation_id,
        decision=args.decision,
        reason=args.reason,
        out=out,
        err=err,
    )


if __name__ == "__main__":
    raise SystemExit(main())
