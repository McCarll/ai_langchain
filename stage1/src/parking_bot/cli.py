"""Command-line interface.

python -m parking_bot.cli ingest [--rebuild]   # SQL schema + seed, docs -> Milvus
python -m parking_bot.cli chat [--thread-id ID] [--debug]
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TextIO

from parking_bot.config import Settings, get_settings
from parking_bot.llm import ConfigurationError, create_embeddings

if TYPE_CHECKING:  # the chatbot module pulls in LangGraph etc.; keep CLI start-up lazy
    from parking_bot.chatbot import BotReply

logger = logging.getLogger("parking_bot.cli")

EXIT_COMMANDS = {"/quit", "/exit", "quit", "exit"}
HELP_TEXT = "Commands: /new (new conversation), /debug (toggle diagnostics), /quit"


def cmd_ingest(settings: Settings, *, rebuild: bool, out: TextIO = sys.stdout) -> int:
    from parking_bot.chatbot import create_repository
    from parking_bot.ingest import ingest_directory
    from parking_bot.vectorstore import create_knowledge_base

    repository = create_repository(settings, seed=True)
    try:
        totals = repository.total_spaces()
    finally:
        repository.close()
    print(f"SQL ready: {sum(totals.values())} spaces {totals}", file=out)

    kb = create_knowledge_base(settings, create_embeddings(settings), drop_old=rebuild)
    report = ingest_directory(
        kb,
        settings.static_docs_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    print(
        f"Vector store ready: {report.documents} documents, {report.chunks} chunks upserted, "
        f"{report.stale_removed} stale removed, {kb.count()} chunks in collection "
        f"({report.private_documents} private document(s) skipped: not embedded).",
        file=out,
    )
    return 0


def run_repl(
    ask: Callable[[str, str], BotReply],
    *,
    thread_id: str,
    debug: bool = False,
    read: Callable[[str], str] = input,
    out: TextIO | None = None,
) -> int:
    """Interactive loop; ``ask(message, thread_id)`` returns a ``BotReply``."""
    out = out or sys.stdout
    print(f"CityPark Central assistant (thread {thread_id}). {HELP_TEXT}", file=out)
    while True:
        try:
            message = read("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=out)
            return 0
        if not message:
            continue
        if message.lower() in EXIT_COMMANDS:
            return 0
        if message == "/new":
            thread_id = uuid.uuid4().hex[:12]
            print(f"Started new conversation {thread_id}.", file=out)
            continue
        if message == "/debug":
            debug = not debug
            print(f"Debug {'on' if debug else 'off'}.", file=out)
            continue
        try:
            reply = ask(message, thread_id)
        except Exception as exc:
            logger.exception("Chat turn failed")
            print(f"bot> Sorry, something went wrong ({type(exc).__name__}).", file=out)
            continue
        print(f"bot> {reply.text}", file=out)
        if debug:
            docs = [d["doc_id"] for d in reply.retrieved_docs]
            print(
                f"     [intent={reply.intent} blocked={reply.blocked} "
                f"latency={reply.latency_s:.2f}s docs={docs} "
                f"guardrails={reply.guardrail_events}]",
                file=out,
            )


def cmd_chat(
    settings: Settings,
    *,
    thread_id: str | None,
    debug: bool,
    persist: bool,
    err: TextIO | None = None,
    read: Callable[[str], str] = input,
) -> int:
    from parking_bot.chatbot import build_chatbot, close_checkpointer, create_checkpointer
    from parking_bot.llm import create_chat_model
    from parking_bot.vectorstore import create_knowledge_base

    llm = create_chat_model(settings)  # fail fast on a missing key, before opening files
    knowledge_base = create_knowledge_base(settings, create_embeddings(settings))
    if knowledge_base.count() == 0:
        print(
            "Warning: the knowledge base is empty, info answers will have no context. "
            "Run `python -m parking_bot.cli ingest` first.",
            file=err or sys.stderr,
        )
    checkpointer = create_checkpointer(settings, persistent=persist)
    try:
        bot = build_chatbot(
            settings, llm=llm, knowledge_base=knowledge_base, checkpointer=checkpointer
        )
        try:
            return run_repl(
                bot.ask, thread_id=thread_id or uuid.uuid4().hex[:12], debug=debug, read=read
            )
        finally:
            bot.close()
    finally:
        close_checkpointer(checkpointer)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parking-bot", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="initialise SQL data and ingest static docs")
    ingest.add_argument("--rebuild", action="store_true", help="drop and recreate the collection")

    chat = sub.add_parser("chat", help="interactive chat")
    chat.add_argument("--thread-id", help="resume an existing conversation")
    chat.add_argument("--debug", action="store_true", help="show intent, docs and guardrails")
    chat.add_argument(
        "--no-persist", action="store_true", help="keep conversation state in memory only"
    )
    return parser


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Milvus Lite's embedded gRPC server logs a harmless "AllocTimestamp not implemented".
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)
    settings = settings or get_settings()
    try:
        if args.command == "ingest":
            return cmd_ingest(settings, rebuild=args.rebuild)
        return cmd_chat(
            settings, thread_id=args.thread_id, debug=args.debug, persist=not args.no_persist
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
