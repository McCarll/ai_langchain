"""Command-line interface of stage 4 (``parking-pipeline``).

parking-pipeline init-db                       # schema + seed + escalations + export outbox
parking-pipeline serve [--host H] [--port P]   # the orchestrator (chat API + admin API + worker)
parking-pipeline chat [--url URL] [--embedded] # customer REPL (HTTP client of `serve` by default)
parking-pipeline demo --offline [--scenario approve|reject|timeout|mcp-down|restart|duplicate]
parking-pipeline status [--id N | --recent N]  # trace of reservations (no names / plates)
parking-pipeline check                         # database, checkpoints, keys, MCP server
parking-pipeline graph [--xray] [--out FILE]   # Mermaid source of the pipeline graph
parking-pipeline load-test [...]               # = python eval/run_load_test.py
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

import httpx
from parking_bot.llm import ConfigurationError

from parking_pipeline.config import PipelineSettings, get_pipeline_settings
from parking_pipeline.sessions import THREAD_TOKEN_PATTERN

if TYPE_CHECKING:
    from parking_admin.chatbot import HitlChatbot, HitlReply

    from parking_pipeline.chatbot import PipelineChatbot
    from parking_pipeline.runtime import PipelineRuntime

logger = logging.getLogger("parking_pipeline.cli")
SCENARIOS = ("approve", "reject", "timeout", "mcp-down", "restart", "duplicate")


def _close_all(closers: list[Callable[[], None]]) -> None:
    while closers:
        closers.pop()()


# ---------------------------------------------------------------------- init-db
def cmd_init_db(settings: PipelineSettings, *, out: TextIO) -> int:
    from parking_mcp.cli import cmd_init_db as init_stage3

    init_stage3(settings, out=out)
    Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Pipeline checkpoints: {settings.checkpoint_db_path}", file=out)
    return 0


# ------------------------------------------------------------------------ serve
def _check_serve_keys(settings: PipelineSettings) -> None:
    from parking_admin.api import require_api_key
    from parking_mcp.config import require_mcp_key

    from parking_pipeline.config import require_chat_key

    require_api_key(settings)
    require_chat_key(settings)
    if settings.mcp_export_mode == "mcp":
        require_mcp_key(settings)


def offline_components(settings: PipelineSettings) -> dict[str, Any]:
    """Scripted LLMs + hashing embeddings + regex guardrails (tests / smoke; no key)."""
    from parking_admin.admin_agent import AdminAgent
    from parking_admin.offline import ScriptedAdminBrain
    from parking_bot.guardrails import Guardrails, RegexPIIDetector
    from parking_bot.ingest import ingest_directory
    from parking_bot.llm import HashingEmbeddings
    from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase

    from parking_pipeline.offline import LoadBrain

    knowledge_base = KnowledgeBase(InMemoryBackend(HashingEmbeddings(dim=256)))
    ingest_directory(knowledge_base, settings.static_docs_dir)
    return {
        "llm": LoadBrain().model(),
        "admin_agent": AdminAgent(ScriptedAdminBrain().model()),
        "knowledge_base": knowledge_base,
        "guardrails": Guardrails(RegexPIIDetector(), allow_list=settings.pii_allow_list),
    }


def build_serve_runtime(settings: PipelineSettings, *, offline: bool) -> PipelineRuntime:
    from parking_pipeline.runtime import build_runtime

    if offline:
        return build_runtime(settings, **offline_components(settings))
    from parking_bot.llm import create_chat_model, create_embeddings
    from parking_bot.vectorstore import create_knowledge_base

    llm = create_chat_model(settings)  # fails fast without OPENAI_API_KEY
    knowledge_base = create_knowledge_base(settings, create_embeddings(settings))
    return build_runtime(settings, llm=llm, knowledge_base=knowledge_base)


def cmd_serve(
    settings: PipelineSettings,
    *,
    host: str | None,
    port: int | None,
    resumer: bool,
    offline: bool,
) -> int:
    import uvicorn

    from parking_pipeline.app import create_pipeline_app
    from parking_pipeline.runtime import CheckpointOwner
    from parking_pipeline.timing import configure_logging

    _check_serve_keys(settings)  # before opening anything
    configure_logging(json_logs=settings.pipeline_log_json, level=logging.INFO)
    owner = CheckpointOwner(settings).acquire()
    try:
        runtime = build_serve_runtime(settings, offline=offline)
        try:
            app = create_pipeline_app(runtime, settings, start_resumer=resumer)
            uvicorn.run(
                app,
                host=host or settings.pipeline_api_host,
                port=port or settings.pipeline_api_port,
                access_log=False,
                log_config=None,
            )
        finally:
            runtime.close()
    finally:
        owner.release()
    return 0


# ------------------------------------------------------------------------- chat
class HttpChatClient:
    """Customer side of ``POST /chat`` / ``GET /chat/{token}/notices``.

    The server issues the conversation token (signed, unguessable); this client maps
    the REPL's local conversation label to it. A label that already *is* a token
    (``--thread-id <token>``) resumes that conversation.
    """

    def __init__(
        self,
        url: str,
        key: str,
        *,
        client: httpx.Client | None = None,
        out: TextIO | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self._own = client is None
        self.client = client or httpx.Client(timeout=120)
        self.headers = {"X-Chat-Key": key}
        self.out = out
        self._tokens: dict[str, str] = {}

    def _check(self, response: httpx.Response) -> dict:
        if response.status_code == 401:
            raise ConfigurationError("the orchestrator refused the chat key (PIPELINE_CHAT_KEY)")
        if response.status_code == 403:
            raise ConfigurationError(
                "the orchestrator does not know this conversation token (start a new one "
                "with /new, or drop --thread-id)"
            )
        if response.status_code == 429:
            raise RuntimeError("too many messages - please wait a moment")
        response.raise_for_status()
        return cast(dict, response.json())

    def token_of(self, label: str) -> str | None:
        if label in self._tokens:
            return self._tokens[label]
        return label if re.fullmatch(THREAD_TOKEN_PATTERN, label) else None

    def ask(self, message: str, thread_id: str) -> HitlReply:
        from parking_admin.chatbot import HitlReply

        token = self.token_of(thread_id)
        data = self._check(
            self.client.post(
                f"{self.url}/chat",
                json={"thread_id": token, "message": message},
                headers=self.headers,
            )
        )
        if token is None and self.out is not None:
            print(
                f"     [conversation token {data['thread_id']} - pass it as --thread-id "
                "to continue this conversation later]",
                file=self.out,
            )
        self._tokens[thread_id] = data["thread_id"]
        return HitlReply(
            text=data["reply"],
            intent=data["intent"],
            blocked=data["blocked"],
            latency_s=data["latency_ms"] / 1000,
            last_reservation_id=data["reservation_id"],
            awaiting_admin=data["awaiting_admin"],
            notices=list(data["notices"]),
        )

    def collect_notices(self, thread_id: str) -> list[str]:
        token = self.token_of(thread_id)
        if token is None:  # nothing sent yet: the server has no conversation
            return []
        data = self._check(
            self.client.get(f"{self.url}/chat/{token}/notices", headers=self.headers)
        )
        return list(data["notices"])

    def close(self) -> None:
        if self._own:
            self.client.close()


def _repl(
    bot: HitlChatbot | HttpChatClient,
    settings: PipelineSettings,
    *,
    thread_id: str | None,
    debug: bool,
    read: Callable[[str], str],
    out: TextIO,
) -> int:
    from parking_admin.cli import NoticePoller, with_waiting_hint
    from parking_bot.cli import run_repl

    poller = NoticePoller(cast("HitlChatbot", bot), settings.admin_notice_poll_s, out)
    active_thread = thread_id or uuid.uuid4().hex[:12]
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


def build_embedded_bot(
    settings: PipelineSettings, **components: Any
) -> tuple[PipelineChatbot, list[Callable[[], None]]]:
    """In-process chat in ``outbox`` mode: no MCP key, the admin worker writes."""
    from parking_bot.chatbot import close_checkpointer, create_checkpointer, create_repository
    from parking_mcp.outbox import ExportStore

    from parking_pipeline.chatbot import build_pipeline_chatbot
    from parking_pipeline.recording import DisabledRecordingGateway, OutboxRecordingGateway
    from parking_pipeline.timing import NodeTimings

    closers: list[Callable[[], None]] = []
    repository = create_repository(settings)
    closers.append(repository.close)
    try:
        if "llm" not in components:
            from parking_bot.llm import create_chat_model, create_embeddings
            from parking_bot.vectorstore import create_knowledge_base

            components["llm"] = create_chat_model(settings)
            components["knowledge_base"] = create_knowledge_base(
                settings, create_embeddings(settings)
            )
        components.pop("admin_agent", None)
        checkpointer = create_checkpointer(settings)
        closers.append(lambda: close_checkpointer(checkpointer))
        from parking_bot.reservation import make_clock

        clock = make_clock(settings.timezone)
        gateway = (
            DisabledRecordingGateway()
            if settings.mcp_export_mode == "off"
            else OutboxRecordingGateway(
                ExportStore(repository.session_factory),
                clock,
                wait_s=settings.pipeline_record_wait_s,
                poll_s=settings.pipeline_record_poll_s,
            )
        )
        bot = build_pipeline_chatbot(
            settings,
            gateway=gateway,
            timings=NodeTimings(),
            repository=repository,
            checkpointer=checkpointer,
            clock=clock,
            **components,
        )
    except BaseException:
        _close_all(closers)
        raise
    closers.append(bot.close)
    return bot, closers


def cmd_chat(
    settings: PipelineSettings,
    *,
    url: str | None,
    embedded: bool,
    thread_id: str | None,
    debug: bool,
    read: Callable[[str], str] = input,
    out: TextIO | None = None,
    http_client: httpx.Client | None = None,
) -> int:
    out = out or sys.stdout
    if not embedded:
        from parking_pipeline.config import require_chat_key

        key = require_chat_key(settings).decode()
        target = url or f"http://{settings.pipeline_api_host}:{settings.pipeline_api_port}"
        client = HttpChatClient(target, key, client=http_client, out=out)
        try:
            return _repl(client, settings, thread_id=thread_id, debug=debug, read=read, out=out)
        finally:
            client.close()
    from parking_pipeline.runtime import CheckpointOwner

    owner = CheckpointOwner(settings).acquire()
    try:
        bot, closers = build_embedded_bot(settings)
        try:
            return _repl(bot, settings, thread_id=thread_id, debug=debug, read=read, out=out)
        finally:
            _close_all(closers)
    finally:
        owner.release()


# ----------------------------------------------------------------- status / check
def _trace_reader(settings: PipelineSettings) -> tuple[Any, Callable[[], None]]:
    from parking_bot.db import create_db_engine, create_session_factory

    from parking_pipeline.trace import TraceReader

    engine = create_db_engine(settings.database_url)
    return TraceReader(create_session_factory(engine)), engine.dispose


def _fmt(value: Any) -> str:
    return (
        "-"
        if value is None
        else (f"{value:%m-%d %H:%M:%S}" if hasattr(value, "hour") else str(value))
    )


def cmd_status(
    settings: PipelineSettings, *, reservation_id: int | None, recent: int, out: TextIO, err: TextIO
) -> int:
    from sqlalchemy.exc import OperationalError

    reader, dispose = _trace_reader(settings)
    try:
        traces = (
            [reader.get(reservation_id)] if reservation_id is not None else reader.recent(recent)
        )
    except OperationalError:
        print("The database is not initialised (run `parking-pipeline init-db`).", file=err)
        return 1
    finally:
        dispose()
    if reservation_id is not None and traces[0] is None:
        print(f"Reservation #{reservation_id} not found.", file=err)
        return 1
    found = [t for t in traces if t is not None]
    if not found:
        print("No escalated reservations yet.", file=out)
    for t in found:
        durations = t.durations()
        e2e = durations["create_to_record_s"]
        print(
            f"#{t.reservation_id:<5} {t.stage:<18} status={t.status:<8} "
            f"queued={_fmt(t.queued_at)} decided={_fmt(t.decided_at)} "
            f"export={t.export_status or '-'}/{t.export_outcome or '-'} "
            f"attempts={t.export_attempts} e2e={'-' if e2e is None else f'{e2e:.1f}s'} "
            f"thread={t.thread_hash}"
            + (f" error={t.last_error_code}" if t.last_error_code else ""),
            file=out,
        )
    return 0


def cmd_check(settings: PipelineSettings, *, out: TextIO) -> int:
    """Database, checkpoint file, keys and MCP connectivity; exit code 0/1."""
    from parking_admin.api import require_api_key
    from parking_mcp.config import require_mcp_key
    from parking_mcp.writers import create_writer
    from sqlalchemy import text

    from parking_pipeline.config import require_chat_key
    from parking_pipeline.runtime import CheckpointOwner

    problems = 0

    def report(ok: bool, what: str) -> None:
        nonlocal problems
        problems += 0 if ok else 1
        print(f"[{'ok' if ok else 'FAIL'}] {what}", file=out)

    print(
        f"record mode: {settings.pipeline_record_mode}; export mode: {settings.mcp_export_mode}",
        file=out,
    )
    reader, dispose = _trace_reader(settings)
    try:
        with reader._session_factory() as session:
            session.execute(text("SELECT count(*) FROM escalations"))
            session.execute(text("SELECT count(*) FROM reservation_exports"))
        report(True, "database reachable and initialised")
    except Exception as exc:
        report(False, f"database: {type(exc).__name__} (run `parking-pipeline init-db`)")
    finally:
        dispose()
    try:
        owner = CheckpointOwner(settings).acquire()
        owner.release()
        report(True, f"checkpoint file free to own: {settings.checkpoint_db_path}")
    except ConfigurationError:
        print("[info] the checkpoint file is owned by a running orchestrator", file=out)
    for name, check in (
        ("ADMIN_API_KEY", require_api_key),
        ("PIPELINE_CHAT_KEY", require_chat_key),
    ):
        try:
            check(settings)
            report(True, f"{name} set")
        except ConfigurationError as exc:
            report(False, str(exc))
    if settings.mcp_export_mode == "mcp":
        try:
            require_mcp_key(settings)
            writer = create_writer(settings)
        except ConfigurationError as exc:
            report(False, f"MCP client: {exc}")
        else:
            assert writer is not None
            report(writer.check(), f"MCP server {settings.mcp_server_url} (handshake + tools/list)")
    print(f"notifier: {settings.admin_notifier}", file=out)
    return 0 if problems == 0 else 1


# ------------------------------------------------------------------------ graph
def render_graph(*, xray: bool) -> str:
    """Mermaid of the pipeline graph, built with offline parts (no key, no DB file)."""
    from langgraph.checkpoint.memory import InMemorySaver
    from parking_bot.db import ParkingRepository, create_db_engine, create_session_factory, init_db

    from parking_pipeline.chatbot import build_pipeline_chatbot
    from parking_pipeline.graph import export_mermaid
    from parking_pipeline.recording import DisabledRecordingGateway
    from parking_pipeline.timing import NodeTimings

    settings = PipelineSettings(
        _env_file=None,
        database_url="sqlite://",
        embedding_provider="hashing",
        guardrails_backend="regex",
        mcp_export_mode="off",
        seed_demo_reservations=False,
    )
    engine = create_db_engine(settings.database_url)
    try:
        init_db(engine, settings.seed_sql_path)
        components = offline_components(settings)
        components.pop("admin_agent")
        bot = build_pipeline_chatbot(
            settings,
            gateway=DisabledRecordingGateway(),
            timings=NodeTimings(),
            repository=ParkingRepository(create_session_factory(engine)),
            checkpointer=InMemorySaver(),
            **components,
        )
        try:
            return export_mermaid(bot.graph, xray=xray)
        finally:
            bot.close()
    finally:
        engine.dispose()


def cmd_graph(*, xray: bool, output: Path | None, out: TextIO) -> int:
    mermaid = render_graph(xray=xray)
    if output is None:
        print(mermaid, file=out)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(mermaid, encoding="utf-8")
        print(f"Mermaid graph written to {output}", file=out)
    return 0


# ------------------------------------------------------------------------- demo
def cmd_demo(*, offline: bool, scenario: str, output_dir: Path | None, out: TextIO) -> int:
    from parking_pipeline.demo import SCENARIOS as DEMO_SCENARIOS
    from parking_pipeline.demo import run_pipeline_demo

    chosen = next(s for s in DEMO_SCENARIOS if s == scenario)  # argparse limits the choices
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    result = run_pipeline_demo(chosen, offline=offline, out=out, output_dir=output_dir)
    return 0 if result.ok else 1


# -------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parking-pipeline", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create/upgrade the shared database (idempotent)")

    serve = sub.add_parser("serve", help="the orchestrator: chat + admin API + worker")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--no-resumer", action="store_true", help="resume only on customer polls")
    serve.add_argument(
        "--offline",
        action="store_true",
        help="scripted LLMs + hashing embeddings (tests/smoke only, no OpenAI key)",
    )

    chat = sub.add_parser("chat", help="customer chat REPL")
    chat.add_argument("--url", help="orchestrator URL (default: PIPELINE_API_HOST/PORT)")
    chat.add_argument("--embedded", action="store_true", help="run the graph in this process")
    chat.add_argument("--thread-id")
    chat.add_argument("--debug", action="store_true")

    demo = sub.add_parser("demo", help="single-process end-to-end demo")
    demo.add_argument("--offline", action="store_true", help="scripted LLMs, no API key needed")
    demo.add_argument("--scenario", choices=SCENARIOS, default="approve")
    demo.add_argument("--output-dir", type=Path, help="keep the demo files here (default: temp)")

    status = sub.add_parser("status", help="trace of escalated reservations")
    group = status.add_mutually_exclusive_group()
    group.add_argument("--id", type=int, dest="reservation_id")
    group.add_argument("--recent", type=int, default=20)

    sub.add_parser("check", help="check database, checkpoints, keys and the MCP server")
    graph = sub.add_parser("graph", help="Mermaid source of the pipeline graph")
    graph.add_argument("--xray", action="store_true", help="expand the stage 1 subgraph")
    graph.add_argument("--out", type=Path, dest="output")

    sub.add_parser("load-test", help="load test; options: load-test --help")
    return parser


def main(
    argv: Sequence[str] | None = None,
    settings: PipelineSettings | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["load-test"]:  # its own options (see parking_pipeline.loadtest)
        from parking_pipeline.loadtest.runner import main as load_main

        return load_main(arguments[1:], out=out)
    args = build_parser().parse_args(arguments)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)
    out, err = out or sys.stdout, err or sys.stderr
    try:
        if args.command == "demo":
            return cmd_demo(
                offline=args.offline, scenario=args.scenario, output_dir=args.output_dir, out=out
            )
        if args.command == "graph":
            return cmd_graph(xray=args.xray, output=args.output, out=out)
        return _run_command(args, settings or get_pipeline_settings(), out=out, err=err)
    except (ConfigurationError, ValueError) as exc:  # pydantic ValidationError is a ValueError
        print(f"Configuration error: {exc}", file=err)
        return 2


def _run_command(
    args: argparse.Namespace, settings: PipelineSettings, *, out: TextIO, err: TextIO
) -> int:
    handlers: dict[str, Callable[[], int]] = {
        "init-db": lambda: cmd_init_db(settings, out=out),
        "serve": lambda: cmd_serve(
            settings,
            host=args.host,
            port=args.port,
            resumer=not args.no_resumer,
            offline=args.offline,
        ),
        "chat": lambda: cmd_chat(
            settings,
            url=args.url,
            embedded=args.embedded,
            thread_id=args.thread_id,
            debug=args.debug,
            out=out,
        ),
        "status": lambda: cmd_status(
            settings, reservation_id=args.reservation_id, recent=args.recent, out=out, err=err
        ),
        "check": lambda: cmd_check(settings, out=out),
    }
    return handlers[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
