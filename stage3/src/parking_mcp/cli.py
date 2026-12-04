"""Command-line interface of stage 3.

parking-mcp serve-mcp [--host H] [--port P] [--transport http|stdio]   # the MCP server
parking-mcp serve-admin [--host H] [--port P]   # stage 2 admin API + worker + exporter
parking-mcp init-db                             # stage 2 schema + export outbox table
parking-mcp exports [--limit N]                 # export outbox (no names / plates)
parking-mcp flush                               # export what is due now (no worker needed)
parking-mcp retry ID                            # queue an export again
parking-mcp backfill --since YYYY-MM-DD         # export older approvals (explicit)
parking-mcp check                               # configuration, file, MCP connectivity
parking-mcp rotate-output [--accept-external-change]   # archive the file (server side)
parking-mcp demo [--offline] [--scenario approve|reject|timeout|mcp-down]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from parking_bot.llm import ConfigurationError

from parking_mcp.config import McpSettings, get_mcp_settings

if TYPE_CHECKING:
    from parking_admin.service import AdminService

    from parking_mcp.exporter import ReservationExporter

logger = logging.getLogger("parking_mcp.cli")


def _close_all(closers: list[Callable[[], None]]) -> None:
    while closers:
        closers.pop()()


# ------------------------------------------------------------------- servers
def cmd_serve_mcp(
    settings: McpSettings, *, host: str | None, port: int | None, transport: str
) -> int:
    from parking_mcp.server import run_server

    updates = {k: v for k, v in (("mcp_host", host), ("mcp_port", port)) if v is not None}
    run_server(settings.model_copy(update=updates), transport=transport)
    return 0


def cmd_serve_admin(settings: McpSettings, *, host: str | None, port: int | None) -> int:
    import uvicorn
    from parking_admin.api import require_api_key

    from parking_mcp.wiring import create_admin_app, create_admin_with_export

    require_api_key(settings)  # fail before opening the database / notifier
    service, exporter, closers = create_admin_with_export(settings)
    try:
        app = create_admin_app(service, exporter, settings)
        uvicorn.run(app, host=host or settings.admin_api_host, port=port or settings.admin_api_port)
    finally:
        _close_all(closers)
    return 0


# ---------------------------------------------------------------- operations
def cmd_init_db(settings: McpSettings, *, out: TextIO) -> int:
    from parking_admin.cli import cmd_init_db as init_stage2
    from parking_bot.chatbot import create_repository

    from parking_mcp.outbox import ExportStore

    init_stage2(settings, out=out)
    repository = create_repository(settings)
    try:
        from parking_admin.chatbot import engine_of

        ExportStore.ensure_schema(engine_of(repository))
    finally:
        repository.close()
    print("Export outbox ready (table reservation_exports).", file=out)
    return 0


def _operations(
    settings: McpSettings,
) -> tuple[AdminService, ReservationExporter, list[Callable[[], None]]]:
    from parking_admin.notifier import ConsoleNotifier

    from parking_mcp.wiring import create_admin_with_export

    if settings.mcp_export_mode == "off":
        raise ConfigurationError("MCP_EXPORT_MODE=off: the export is disabled")
    cli_settings = settings.model_copy(update={"admin_llm_enabled": False})
    service, exporter, closers = create_admin_with_export(
        cli_settings, notifier=ConsoleNotifier(sys.stderr)
    )
    assert exporter is not None
    return service, exporter, closers


def cmd_exports(settings: McpSettings, *, limit: int, out: TextIO) -> int:
    _service, exporter, closers = _operations(settings)
    try:
        rows = exporter.store.list_recent(limit)
        if not rows:
            print("The export outbox is empty.", file=out)
        for r in rows:
            written = f"{r.written_at:%Y-%m-%d %H:%M:%S}" if r.written_at else "-"
            print(
                f"#{r.reservation_id:<5} {r.status:<8} attempts={r.attempts:<3} "
                f"outcome={r.outcome or '-':<9} writer={r.writer or '-':<5} written={written}"
                + (f"  last_error={r.last_error}" if r.last_error else ""),
                file=out,
            )
    finally:
        _close_all(closers)
    return 0


def cmd_flush(settings: McpSettings, *, out: TextIO) -> int:
    _service, exporter, closers = _operations(settings)
    try:
        counts = exporter.flush()
    finally:
        _close_all(closers)
    print(" ".join(f"{k}={v}" for k, v in counts.items()), file=out)
    return 0 if counts["queued"] == 0 and counts["failed"] == 0 else 1


def cmd_retry(settings: McpSettings, *, reservation_id: int, out: TextIO, err: TextIO) -> int:
    _service, exporter, closers = _operations(settings)
    try:
        if not exporter.requeue(reservation_id):
            print(f"No retryable export row for reservation #{reservation_id}.", file=err)
            return 1
    finally:
        _close_all(closers)
    print(f"Export of reservation #{reservation_id} queued again.", file=out)
    return 0


def cmd_backfill(settings: McpSettings, *, since: datetime, out: TextIO) -> int:
    _service, exporter, closers = _operations(settings)
    try:
        queued = exporter.backfill(since)
    finally:
        _close_all(closers)
    print(f"{queued} approved reservation(s) since {since:%Y-%m-%d} queued for export.", file=out)
    return 0


def cmd_check(settings: McpSettings, *, out: TextIO) -> int:
    """Configuration, output file permissions (server side) and MCP connectivity."""
    from parking_mcp.config import check_server_settings
    from parking_mcp.server import sink_from_settings
    from parking_mcp.sink import SinkError
    from parking_mcp.writers import create_writer

    problems = 0

    def report(ok: bool, what: str) -> None:
        nonlocal problems
        problems += 0 if ok else 1
        print(f"[{'ok' if ok else 'FAIL'}] {what}", file=out)

    print(f"export mode: {settings.mcp_export_mode}", file=out)
    try:
        check_server_settings(settings)
        report(True, "server settings (key, bind, output path)")
    except ConfigurationError as exc:
        report(False, f"server settings: {exc}")
    try:
        sink_from_settings(settings).check()
        report(True, f"output file writable here: {settings.output_path}")
    except SinkError as exc:
        print(f"[info] output file not usable from this process ({exc})", file=out)
    if settings.mcp_export_mode == "mcp":
        try:
            writer = create_writer(settings)
        except ConfigurationError as exc:
            report(False, f"client settings: {exc}")
        else:
            assert writer is not None
            reachable = writer.check()
            report(reachable, f"MCP server {settings.mcp_server_url} (handshake + tools/list)")
    return 0 if problems == 0 else 1


def cmd_rotate_output(settings: McpSettings, *, accept: bool, out: TextIO, err: TextIO) -> int:
    """Archive the reservations file + journal (run where the file lives: the server)."""
    from parking_mcp.server import sink_from_settings
    from parking_mcp.sink import SinkError

    sink = sink_from_settings(settings)
    try:
        result = sink.rotate(accept_external_change=accept)
    except SinkError as exc:  # incl. IntegrityError (changed externally, not acknowledged)
        print(f"Not rotated: {exc}", file=err)
        return 1
    if result.archive is None and result.carried == 0:
        print("Nothing to rotate (no reservations file yet).", file=out)
        return 0
    where = result.archive if result.archive is not None else "(no file was left to archive)"
    print(
        f"Archived {result.lines} line(s) to {where}; "
        f"{result.carried} idempotency key(s) carried into the new journal.",
        file=out,
    )
    return 0


# ---------------------------------------------------------------------- demo
def cmd_demo(*, offline: bool, scenario: str, output_dir: Path | None, out: TextIO) -> int:
    from parking_mcp.demo import SCENARIOS, run_demo

    chosen = next(s for s in SCENARIOS if s == scenario)  # argparse limits the choices
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    result = run_demo(chosen, offline=offline, out=out, output_dir=output_dir)
    return 0 if result.ok else 1


# -------------------------------------------------------------------- parser
def _date(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD or YYYY-MM-DDTHH:MM") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parking-mcp", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    mcp = sub.add_parser("serve-mcp", help="MCP server writing the reservations file")
    mcp.add_argument("--host")
    mcp.add_argument("--port", type=int)
    mcp.add_argument("--transport", choices=["http", "stdio"], default="http")

    admin = sub.add_parser("serve-admin", help="admin API + worker + MCP export")
    admin.add_argument("--host")
    admin.add_argument("--port", type=int)

    sub.add_parser("init-db", help="create/upgrade the shared database incl. the outbox")
    exports = sub.add_parser("exports", help="list the export outbox")
    exports.add_argument("--limit", type=int, default=50)
    sub.add_parser("flush", help="export everything that is due now")
    retry = sub.add_parser("retry", help="queue the export of a reservation again")
    retry.add_argument("reservation_id", type=int)
    backfill = sub.add_parser("backfill", help="queue approvals older than the lookback")
    backfill.add_argument("--since", type=_date, required=True)
    sub.add_parser("check", help="check configuration, file and MCP connectivity")
    rotate = sub.add_parser(
        "rotate-output", help="archive the reservations file and start a new one"
    )
    rotate.add_argument(
        "--accept-external-change",
        action="store_true",
        help="the file was moved/truncated/deleted by someone else: rotate anyway",
    )

    demo = sub.add_parser("demo", help="single-process end-to-end demo")
    demo.add_argument("--offline", action="store_true", help="scripted LLM, no API key needed")
    demo.add_argument(
        "--scenario", choices=["approve", "reject", "timeout", "mcp-down"], default="approve"
    )
    demo.add_argument("--output-dir", type=Path, help="keep the demo file here (default: temp)")
    return parser


def main(
    argv: Sequence[str] | None = None,
    settings: McpSettings | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command in {"serve-mcp", "serve-admin"}:
        logging.getLogger("parking_mcp").setLevel(logging.INFO)
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)
    out, err = out or sys.stdout, err or sys.stderr
    try:
        if args.command == "demo":
            return cmd_demo(
                offline=args.offline, scenario=args.scenario, output_dir=args.output_dir, out=out
            )
        return _run_command(args, settings or get_mcp_settings(), out=out, err=err)
    except (ConfigurationError, ValueError) as exc:  # pydantic ValidationError is a ValueError
        print(f"Configuration error: {exc}", file=err)
        return 2


def _run_command(
    args: argparse.Namespace, settings: McpSettings, *, out: TextIO, err: TextIO
) -> int:
    handlers: dict[str, Callable[[], int]] = {
        "serve-mcp": lambda: cmd_serve_mcp(
            settings, host=args.host, port=args.port, transport=args.transport
        ),
        "serve-admin": lambda: cmd_serve_admin(settings, host=args.host, port=args.port),
        "init-db": lambda: cmd_init_db(settings, out=out),
        "exports": lambda: cmd_exports(settings, limit=args.limit, out=out),
        "flush": lambda: cmd_flush(settings, out=out),
        "retry": lambda: cmd_retry(settings, reservation_id=args.reservation_id, out=out, err=err),
        "backfill": lambda: cmd_backfill(settings, since=args.since, out=out),
        "check": lambda: cmd_check(settings, out=out),
        "rotate-output": lambda: cmd_rotate_output(
            settings, accept=args.accept_external_change, out=out, err=err
        ),
    }
    return handlers[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
