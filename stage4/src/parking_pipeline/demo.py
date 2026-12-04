"""Single-process demo of the whole pipeline, printed like a transcript.

customer books (stage 1 subgraph) -> queue_for_admin -> await_admin (interrupt)
-> worker sends the request -> administrator (agent 2 proposes, human confirms)
-> resumer resumes the graph -> record_reservation -> stage 3 exporter -> the real MCP
server app -> reservations file. Every node run is printed with its duration.

Production wiring (``build_runtime``) with offline parts: scripted LLMs (stage 2),
hashing embeddings, regex guardrails, a file SQLite database + SQLite checkpoints in
a temp directory, and the MCP server app in process over ``httpx.ASGITransport``.
"""

from __future__ import annotations

import io
import secrets
import sqlite3
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, TextIO

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver
from parking_admin.admin_agent import AdminAgent
from parking_admin.demo import ADMIN_SCRIPT, DemoClock
from parking_admin.models import AdminDecision
from parking_admin.notifier import ConsoleNotifier
from parking_admin.offline import ScriptedAdminBrain, ScriptedBrain
from parking_bot.db import ParkingRepository, create_db_engine, create_session_factory, init_db
from parking_bot.guardrails import Guardrails, RegexPIIDetector, create_guardrails
from parking_bot.ingest import ingest_directory
from parking_bot.llm import HashingEmbeddings
from parking_bot.vectorstore import InMemoryBackend, KnowledgeBase
from parking_mcp.demo import InProcessMcpServer, mcp_demo_settings
from parking_mcp.formatting import parse_line
from parking_mcp.sink import ReservationFileSink
from pydantic import SecretStr

from parking_pipeline.config import PipelineSettings
from parking_pipeline.runtime import PipelineRuntime, build_runtime

Scenario = Literal["approve", "reject", "timeout", "mcp-down", "restart", "duplicate"]
SCENARIOS: tuple[Scenario, ...] = (
    "approve",
    "reject",
    "timeout",
    "mcp-down",
    "restart",
    "duplicate",
)
THREAD_ID = "demo"
OUTPUT_NAME = "confirmed_reservations.txt"
DEMO_NAME = "John Smith"
DEMO_PLATE = "AB-123-CD"


def pipeline_demo_settings(offline: bool, directory: Path, **overrides: Any) -> PipelineSettings:
    """Stage 3 demo settings + file DB/checkpoints in ``directory`` + throw-away keys."""
    base = mcp_demo_settings(offline, directory / OUTPUT_NAME).model_dump()
    values: dict[str, Any] = {
        **base,
        "database_url": f"sqlite:///{directory / 'parking.db'}",
        "checkpoint_db_path": str(directory / "pipeline_checkpoints.db"),
        "seed_demo_reservations": False,
        "admin_api_key": SecretStr(secrets.token_urlsafe(24)),
        "pipeline_chat_key": SecretStr(secrets.token_urlsafe(24)),
        "pipeline_record_wait_s": 5.0,
        "pipeline_resume_interval_s": 0.2,
        **overrides,
    }
    if offline:
        return PipelineSettings(_env_file=None, **values)
    return PipelineSettings(**values)


def _booking_start(now: datetime) -> datetime:
    return datetime.combine(now.date() + timedelta(days=1), datetime.min.time()).replace(hour=9)


@dataclass
class PipelineDemoEnv:
    """The demo's components; ``rebuild`` = a restarted orchestrator on the same files."""

    settings: PipelineSettings
    clock: DemoClock
    start: datetime
    brain: ScriptedBrain | None
    sink: ReservationFileSink
    server: InProcessMcpServer
    make_runtime: Callable[[], PipelineRuntime]
    runtime: PipelineRuntime
    closers: list[Callable[[], None]] = field(default_factory=list)

    def rebuild(self) -> PipelineRuntime:
        self.runtime.close()
        self.runtime = self.make_runtime()
        return self.runtime

    def close(self) -> None:
        self.runtime.close()
        while self.closers:
            self.closers.pop()()


def build_pipeline_demo_env(
    settings: PipelineSettings,
    *,
    offline: bool,
    out: TextIO,
    llm_factory: Callable[[PipelineSettings], BaseChatModel] | None = None,
) -> PipelineDemoEnv:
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
    closers: list[Callable[[], None]] = [engine.dispose]
    init_db(engine, settings.seed_sql_path)
    repository = ParkingRepository(create_session_factory(engine))
    knowledge_base = KnowledgeBase(InMemoryBackend(HashingEmbeddings(dim=256)))
    ingest_directory(knowledge_base, settings.static_docs_dir)
    guardrails = (
        Guardrails(RegexPIIDetector(), allow_list=settings.pii_allow_list)
        if offline
        else create_guardrails(settings, llm)
    )
    sink = ReservationFileSink(settings.output_path)
    closers.append(sink.close)
    server = InProcessMcpServer(settings, sink)

    def make_runtime() -> PipelineRuntime:
        conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
        try:
            runtime = build_runtime(
                settings,
                llm=llm,
                admin_agent=AdminAgent(admin_llm, max_rounds=settings.admin_agent_max_rounds),
                knowledge_base=knowledge_base,
                notifier=ConsoleNotifier(out),
                repository=repository,
                clock=clock,
                guardrails=guardrails,
                checkpointer=SqliteSaver(conn),
                http_client_factory=server.http_client,
            )
        except BaseException:
            conn.close()
            raise
        runtime.closers.insert(0, conn.close)  # closed last, after the chatbot
        return runtime

    try:
        runtime = make_runtime()
    except BaseException:
        while closers:
            closers.pop()()
        raise
    return PipelineDemoEnv(
        settings, clock, start, brain, sink, server, make_runtime, runtime, closers
    )


@dataclass
class PipelineDemoResult:
    scenario: Scenario
    reservation_id: int | None = None
    final_status: str | None = None
    decision: str | None = None
    recording: dict = field(default_factory=dict)
    recorded_by: str | None = None
    stage: str | None = None
    lines: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    health_trail: list[str] = field(default_factory=list)
    applied: list[bool] = field(default_factory=list)

    @property
    def fields_ok(self) -> bool:
        return len(self.lines) == 1 and parse_line(self.lines[0])[:2] == (DEMO_NAME, DEMO_PLATE)

    @property
    def ok(self) -> bool:
        status = self.recording.get("status")
        if self.scenario == "reject":
            return (
                self.final_status == "rejected"
                and self.decision == "rejected"
                and not self.lines
                and not self.recording
                and len(self.notices) == 1
            )
        recorded = self.final_status == "approved" and self.fields_ok and self.stage == "recorded"
        if self.scenario == "timeout":  # graph ended at the timeout; the worker wrote it
            return recorded and self.decision == "timeout" and self.recorded_by == "worker"
        if self.scenario == "mcp-down":
            return (
                recorded
                and status == "deferred"
                and "defer_recording" in self.nodes
                and "degraded" in self.health_trail
                and self.health_trail[-1] == "ok"
            )
        graph_wrote = status == "written" and self.recorded_by == "graph"
        if self.scenario == "duplicate":
            return recorded and graph_wrote and self.applied.count(True) == 1
        return recorded and graph_wrote and len(self.notices) == 1


class _DemoRun:
    def __init__(self, env: PipelineDemoEnv, scenario: Scenario, out: TextIO) -> None:
        self.env, self.scenario, self.out = env, scenario, out
        self.result = PipelineDemoResult(scenario)
        self._watch(env.runtime)

    @property
    def runtime(self) -> PipelineRuntime:
        return self.env.runtime

    def say(self, text: str) -> None:
        print(text, file=self.out, flush=True)

    def _watch(self, runtime: PipelineRuntime) -> None:
        def listener(event: str, fields: dict[str, Any]) -> None:
            if event == "node":
                self.result.nodes.append(str(fields["node"]))
                self.say(f"     [graph] {fields['node']} ({fields['ms']} ms)")

        runtime.timings.add_listener(listener)

    def book(self) -> int | None:
        turns = self.env.brain.turns if self.env.brain is not None else _live_turns(self.env.start)
        for text in turns:
            self.say(f"you> {text}")
            reply = self.runtime.bot.ask(text, THREAD_ID)
            self.say(f"bot> {reply.text}")
            if reply.awaiting_admin:
                self.result.reservation_id = reply.last_reservation_id
                self.say(f"     [paused at await_admin: request #{reply.last_reservation_id}]")
        return self.result.reservation_id

    def admin(self, texts: list[str]) -> None:
        for text in texts:
            self.say(f"admin> {text}")
            answer = self.runtime.service.handle_admin_text(
                text, sender="console", source="console"
            )
            for line in answer.reply.splitlines():
                self.say(f"[admin agent] {line}")

    def resume(self, label: str) -> None:
        self.say(f"--- resumer ({label}) ---")
        self.runtime.resumer.run_once()

    def notices(self) -> None:
        found = self.runtime.bot.collect_notices(THREAD_ID)
        for notice in found:
            self.say(f"bot> [notice] {notice}")
        self.result.notices += found

    def tick(self, label: str) -> None:
        self.say(f"--- worker tick ({label}) ---")
        self.runtime.service.tick_extensions()
        health = self.runtime.health().status
        self.result.health_trail.append(health)
        rid = self.result.reservation_id
        export = self.runtime.export_store.get(rid) if rid else None
        state = "no export row" if export is None else f"export {export.status}"
        if export is not None and export.last_error:
            state += f" ({export.last_error}, attempt {export.attempts})"
        self.say(f"     [{state}; /pipeline/health: {health}]")

    def summary(self, rid: int) -> None:
        bot = self.runtime.bot
        record = self.runtime.service.admin_repo.get(rid)
        values = bot.graph.get_state(bot._cfg(THREAD_ID)).values
        self.result.final_status = record.status if record else None
        self.result.decision = values.get("decision")
        self.result.recording = dict(values.get("recording") or {})
        trace = bot.pipeline_status(rid)
        if trace is not None:
            self.result.stage, self.result.recorded_by = trace.stage, trace.recorded_by
        self.result.lines = self.env.sink.lines()
        self.say(
            f"=== request #{rid}: {self.result.final_status}; graph decision: "
            f"{self.result.decision}; recording: {self.result.recording or '-'} ==="
        )
        if trace is not None:
            durations = ", ".join(
                f"{k}={v:.2f}" for k, v in trace.durations().items() if v is not None
            )
            self.say(
                f"trace: stage={trace.stage} export={trace.export_status or '-'} "
                f"outcome={trace.export_outcome or '-'} recorded_by={trace.recorded_by or '-'} "
                f"attempts={trace.export_attempts} {durations}"
            )
        self.say(f"node timings: {self.runtime.timings.snapshot()}")
        self.say(f"$ cat {self.env.sink.path.name}")
        for line in self.result.lines or ["(file is empty or absent: nothing was recorded)"]:
            self.say(line)


def _live_turns(start: datetime) -> tuple[str, ...]:
    return (
        "I'd like to book a parking space",
        f"My name is {DEMO_NAME}",
        f"Car {DEMO_PLATE}, on {start:%A %d %B %Y} from 09:00 to 17:00",
        "yes",
    )


def _decide_twice(run: _DemoRun, rid: int) -> None:
    run.say(f"--- two administrators approve #{rid} at the same moment (REST + Telegram) ---")
    barrier = threading.Barrier(2)

    def decide(source: str) -> None:
        barrier.wait()
        result = run.runtime.service.decide(
            AdminDecision(reservation_id=rid, decision="approve", decided_by=source, source="rest")
        )
        run.result.applied.append(result.applied)

    threads = [threading.Thread(target=decide, args=(s,)) for s in ("rest", "telegram")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    run.say(f"     [applied: {sorted(run.result.applied)}]")


def _scenario(run: _DemoRun, rid: int) -> None:
    env, scenario = run.env, run.scenario
    if scenario == "approve":
        run.admin([text.format(rid=rid) for text in ADMIN_SCRIPT["approve"]])
        run.resume("decision found: resume the graph")
        run.notices()
    elif scenario == "reject":
        run.admin([text.format(rid=rid) for text in ADMIN_SCRIPT["reject"]])
        run.resume("decision found: resume the graph")
        run.notices()
    elif scenario == "timeout":
        timeout = env.settings.admin_decision_timeout_s
        run.say(f"--- {timeout} s pass without an answer from the administrator ---")
        env.clock.advance(timeout + 1)
        run.runtime.service.sweep()
        run.notices()  # the customer's poll resumes the graph with the timeout
        run.admin([f"approve {rid}"])  # a late, explicit decision is still applied
        run.tick("the graph has ended: the worker writes")
        run.notices()
    elif scenario == "mcp-down":
        env.server.down = True
        run.say("--- the MCP server is DOWN (connection refused) ---")
        run.admin([f"approve {rid}"])
        run.resume("decision found: resume the graph")
        run.notices()
        backoff = env.settings.admin_retry_max_backoff_s + 1
        for _ in range(env.settings.mcp_max_send_attempts):
            env.clock.advance(backoff)
            run.tick("retry while the server is down")
        env.server.down = False
        run.say("--- the MCP server is back ---")
        env.clock.advance(backoff)
        run.tick("retry")
    elif scenario == "restart":
        run.admin([f"approve {rid}"])
        run.say("--- the orchestrator crashes before the graph is resumed; restart ---")
        run._watch(env.rebuild())
        run.resume("after the restart: decision found, resume the graph")
        run.notices()
    else:  # duplicate
        _decide_twice(run, rid)
        run.resume("decision found: resume the graph")
        replay = run.runtime.exporter.export_one(rid) if run.runtime.exporter else None
        run.say(f"     [replayed export of #{rid}: {replay.status if replay else '-'}]")
        run.notices()


def run_pipeline_demo(
    scenario: Scenario = "approve",
    *,
    offline: bool = True,
    out: TextIO | None = None,
    output_dir: Path | None = None,
    llm_factory: Callable[[PipelineSettings], BaseChatModel] | None = None,
) -> PipelineDemoResult:
    out = out or sys.stdout
    with tempfile.TemporaryDirectory(prefix="parking-pipeline-demo-") as tmp:
        directory = output_dir or Path(tmp)
        settings = pipeline_demo_settings(offline, directory)
        env = build_pipeline_demo_env(settings, offline=offline, out=out, llm_factory=llm_factory)
        try:
            run = _DemoRun(env, scenario, out)
            mode = "offline" if offline else "OpenAI"
            run.say(f"=== pipeline demo: scenario '{scenario}' ({mode}) ===")
            run.say(f"     reservations file: {env.sink.path}")
            rid = run.book()
            if rid is None:
                run.say("The booking was not completed; nothing to escalate.")
                return run.result
            run.say("--- worker: dispatching the approval request ---")
            run.runtime.service.dispatch_queued()
            _scenario(run, rid)
            run.summary(rid)
            run.say(f"=== {'OK' if run.result.ok else 'NOT OK'} ===")
            return run.result
        finally:
            env.close()


def run_all(offline: bool = True) -> dict[str, bool]:
    """Every scenario quietly (tests / CI)."""
    return {s: run_pipeline_demo(s, offline=offline, out=io.StringIO()).ok for s in SCENARIOS}
