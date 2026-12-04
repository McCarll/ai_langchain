"""Scenario evaluation of the human-in-the-loop flow (``eval/run_hitl_eval.py``).

Every scenario runs the real components (stage 1 graph as subgraph, interrupt/resume,
outbox, admin service, the admin agent's tool-calling loop, notices) and asserts the
observable outcome as a list of named checks: database status, what the customer
was told and how often, what the admin agent did (tools, LLM calls). A scenario
passes only if all its checks pass.

Reported per scenario: checks passed, admin-agent LLM calls and tools, and the
in-process decision-to-notice time (it excludes the REPL's poll interval and the
LLM latency of the admin turn, so it is not an end-to-end system latency).
"""

from __future__ import annotations

import io
import sqlite3
import statistics
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from parking_admin.demo import (
    REJECT_REASON,
    THREAD_ID,
    DemoEnv,
    admin_script,
    build_demo_env,
    demo_settings,
)
from parking_admin.models import AdminDecision, AdminMessage
from parking_admin.notifier import ConsoleNotifier, DeliveryReceipt, NotifierError
from parking_admin.service import TextReply

INFO_QUESTION = "What are the opening hours?"


@dataclass
class ScenarioResult:
    name: str
    checks: dict[str, bool]
    detail: str = ""
    latency_s: float | None = None
    admin_llm_calls: int = 0
    tools: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    @property
    def failed_checks(self) -> list[str]:
        return [name for name, ok in self.checks.items() if not ok]


@dataclass
class EvalReport:
    mode: str
    results: list[ScenarioResult] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def checks(self) -> tuple[int, int]:
        values = [ok for r in self.results for ok in r.checks.values()]
        return sum(values), len(values)

    def latency(self, quantile: float) -> float | None:
        values = sorted(r.latency_s for r in self.results if r.latency_s is not None)
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        return statistics.quantiles(values, n=100, method="inclusive")[int(quantile * 100) - 1]


class _FlakyNotifier(ConsoleNotifier):
    """Fails the first ``failures`` sends (simulates a Telegram outage)."""

    def __init__(self, failures: int) -> None:
        super().__init__(io.StringIO())
        self.failures = failures

    def send_request(self, message: AdminMessage) -> DeliveryReceipt:
        if self.failures:
            self.failures -= 1
            raise NotifierError("simulated outage")
        return super().send_request(message)


# ------------------------------------------------------------------ helpers
def _book(env: DemoEnv) -> int | None:
    from parking_admin.demo import _user_turns

    reply = None
    for text in _user_turns(env.start, env.brain):
        reply = env.bot.ask(text, THREAD_ID)
    return reply.last_reservation_id if reply is not None and reply.awaiting_admin else None


def _admin(env: DemoEnv, text: str, tools: list[str]) -> TextReply:
    answer = env.service.handle_admin_text(text, sender="eval", source="console")
    tools.extend(answer.tool_calls)
    return answer


def _status(env: DemoEnv, rid: int) -> str | None:
    record = env.admin_repo.get(rid)
    return record.status if record else None


def _timed_notices(env: DemoEnv) -> tuple[list[str], float]:
    started = time.perf_counter()
    notices = env.bot.collect_notices(THREAD_ID)
    return notices, time.perf_counter() - started


# ---------------------------------------------------------------- scenarios
def scenario_agent_approve(env: DemoEnv, rid: int) -> ScenarioResult:
    """Free text -> LLM tool calls -> proposal -> explicit confirm -> one notice."""
    tools: list[str] = []
    env.service.dispatch_queued()
    list_text, propose_text, confirm_text = admin_script("approve", rid)
    listing = _admin(env, list_text, tools)
    propose = _admin(env, propose_text, tools)
    untouched = _status(env, rid) == "pending" and env.bot.collect_notices(THREAD_ID) == []
    confirm = _admin(env, confirm_text, tools)
    notices, latency = _timed_notices(env)
    record = env.admin_repo.get(rid)
    checks = {
        "agent listed the request via a tool": listing.tool_calls == ["list_pending_requests"]
        and f"#{rid}" in listing.reply,
        "agent proposed approve for the referenced request": [
            (p.reservation_id, p.decision) for p in propose.proposals
        ]
        == [(rid, "approve")],
        "proposal alone recorded and told nothing": propose.applied is None and untouched,
        "confirm applied the decision": confirm.applied is True,
        "status approved, decided by the confirming admin": record is not None
        and record.status == "approved"
        and record.decided_by == "eval",
        "customer told exactly once": len(notices) == 1 and "APPROVED" in notices[0],
        "no second notice": env.bot.collect_notices(THREAD_ID) == [],
    }
    return ScenarioResult("agent: list, propose approve, confirm", checks, "", latency, 0, tools)


def scenario_agent_reject(env: DemoEnv, rid: int) -> ScenarioResult:
    tools: list[str] = []
    env.service.dispatch_queued()
    first, *rest = admin_script("reject", rid)
    propose = _admin(env, first, tools)
    pending_after_proposal = _status(env, rid) == "pending" and not env.bot.collect_notices(
        THREAD_ID
    )
    (confirm,) = (_admin(env, t, tools) for t in rest)
    notices, latency = _timed_notices(env)
    checks = {
        "agent proposed reject with the stated reason": [
            (p.reservation_id, p.decision, p.reason) for p in propose.proposals
        ]
        == [(rid, "reject", REJECT_REASON)],
        "nothing recorded or told before confirm": pending_after_proposal,
        "confirm applied the rejection": confirm.applied is True
        and _status(env, rid) == "rejected",
        "reason quoted to the customer once": len(notices) == 1
        and f'Reason: "{REJECT_REASON}"' in notices[0],
    }
    return ScenarioResult("agent: propose reject, confirm", checks, "", latency, 0, tools)


def scenario_ambiguous_ack(env: DemoEnv, rid: int) -> ScenarioResult:
    """Bare "ok"/"yes"/"no" and an expired proposal never record a decision."""
    tools: list[str] = []
    env.service.dispatch_queued()
    answers = [_admin(env, text, tools) for text in ("ok", "yes", "no")]
    untouched = _status(env, rid) == "pending" and env.bot.collect_notices(THREAD_ID) == []
    env.clock.advance(env.settings.admin_proposal_ttl_s + 1)
    late_confirm = _admin(env, f"confirm {rid}", tools)
    checks = {
        "no reply recorded a decision": all(a.applied is None for a in answers),
        "request still pending, customer told nothing": untouched,
        "expired proposal cannot be confirmed": late_confirm.applied is False
        and _status(env, rid) == "pending",
    }
    return ScenarioResult("bare ok/yes/no never decide", checks, "", None, 0, tools)


def scenario_timeout(env: DemoEnv, rid: int) -> ScenarioResult:
    tools: list[str] = []
    env.service.dispatch_queued()
    env.clock.advance(env.settings.admin_decision_timeout_s + 1)
    report = env.service.sweep()
    timeout_notices = env.bot.collect_notices(THREAD_ID)
    _admin(env, f"approve {rid}", tools)
    late, latency = _timed_notices(env)
    checks = {
        "sweep reminded and timed out": report.timed_out == [rid] and report.reminded == [rid],
        "customer told 'no answer yet' once": len(timeout_notices) == 1
        and "has not responded" in timeout_notices[0],
        "wait ended, request stays pending until decided": not env.bot.is_waiting(THREAD_ID),
        "late explicit decision delivered once": len(late) == 1 and "APPROVED" in late[0],
    }
    return ScenarioResult("timeout + late approve", checks, "", latency, 0, tools)


def scenario_detach(env: DemoEnv, rid: int) -> ScenarioResult:
    tools: list[str] = []
    status = env.bot.ask("any news on my booking status?", THREAD_ID)
    answer = env.bot.ask(INFO_QUESTION, THREAD_ID)
    env.service.dispatch_queued()
    _admin(env, f"approve {rid}", tools)
    notices, latency = _timed_notices(env)
    checks = {
        "status question keeps the wait": status.intent == "status" and status.awaiting_admin,
        "info question answered by stage 1": answer.intent != "status" and bool(answer.text),
        "info question ended the wait": not env.bot.is_waiting(THREAD_ID),
        "later decision still delivered once": len(notices) == 1 and "APPROVED" in notices[0],
    }
    return ScenarioResult("status vs. info question while waiting", checks, "", latency, 0, tools)


def scenario_duplicate(env: DemoEnv, rid: int) -> ScenarioResult:
    env.service.dispatch_queued()
    first = env.service.decide(AdminDecision(reservation_id=rid, decision="approve"))
    second = env.service.decide(AdminDecision(reservation_id=rid, decision="approve"))
    notices, latency = _timed_notices(env)
    notices += env.bot.collect_notices(THREAD_ID)
    checks = {
        "first decision applied, replay is a no-op": first.applied and not second.applied,
        "one notice in total": len(notices) == 1,
    }
    return ScenarioResult("duplicate decision", checks, "", latency)


def scenario_notifier_outage(env: DemoEnv, rid: int) -> ScenarioResult:
    """A long outage degrades /health but the request is retried until it is sent."""
    attempts = env.settings.admin_max_send_attempts
    env.service.notifier = _FlakyNotifier(failures=attempts + 2)
    for _ in range(attempts):
        env.service.dispatch_queued()
        env.clock.advance(env.settings.admin_retry_max_backoff_s + 1)
    degraded = env.service.health()["status"] == "degraded"
    failed_row = env.service.store.get(rid)
    sent = 0
    for _ in range(3):
        sent += env.service.dispatch_queued()
        env.clock.advance(env.settings.admin_retry_max_backoff_s + 1)
    tools: list[str] = []
    _admin(env, f"approve {rid}", tools)
    notices, latency = _timed_notices(env)
    checks = {
        "marked failed after max attempts": failed_row is not None
        and failed_row.status == "failed",
        "health reports degraded": degraded,
        "still retried and sent exactly once": sent == 1,
        "health ok again": env.service.health()["status"] == "ok",
        "decision delivered once": len(notices) == 1,
    }
    return ScenarioResult("notifier outage, retry, recovery", checks, "", latency, 0, tools)


def scenario_restart(env: DemoEnv, rid: int) -> ScenarioResult:
    """Chat process restarts while waiting (file DB + SQLite checkpoints)."""
    assert env.rebuild_bot is not None and env.checkpoint_path is not None
    env.bot.close()
    env.close_checkpointer()
    env.service.dispatch_queued()
    tools: list[str] = []
    _admin(env, f"reject {rid} closed for maintenance", tools)
    conn = sqlite3.connect(env.checkpoint_path, check_same_thread=False)
    env.closers.append(conn.close)
    env.bot = env.rebuild_bot(SqliteSaver(conn))
    waiting = env.bot.is_waiting(THREAD_ID)
    notices, latency = _timed_notices(env)
    checks = {
        "restarted chat still paused on the request": waiting,
        "decision made while it was down delivered once": len(notices) == 1
        and "REJECTED" in notices[0],
        "graph resumed and no duplicate": not env.bot.is_waiting(THREAD_ID)
        and env.bot.collect_notices(THREAD_ID) == [],
    }
    return ScenarioResult("chat restart (file DB + checkpoints)", checks, "", latency, 0, tools)


Scenario = Callable[[DemoEnv, int], ScenarioResult]
SCENARIOS: tuple[Scenario, ...] = (
    scenario_agent_approve,
    scenario_agent_reject,
    scenario_ambiguous_ack,
    scenario_timeout,
    scenario_detach,
    scenario_duplicate,
    scenario_notifier_outage,
    scenario_restart,
)
#: scenarios that need a file database and a SQLite checkpointer
_FILE_BACKED = {scenario_restart}


def _build(offline: bool, workdir: Path, file_backed: bool) -> DemoEnv:
    settings = demo_settings(offline)
    if not file_backed:
        return build_demo_env(settings, offline=offline, out=io.StringIO())
    settings = settings.model_copy(update={"database_url": f"sqlite:///{workdir / 'parking.db'}"})
    path = workdir / "checkpoints.db"
    conn = sqlite3.connect(path, check_same_thread=False)
    env = build_demo_env(
        settings, offline=offline, out=io.StringIO(), checkpointer=SqliteSaver(conn)
    )
    env.checkpoint_path = path
    env.close_checkpointer = conn.close
    env.closers.insert(1, conn.close)  # after the bot, before the engine
    return env


def run_evaluation(
    *, offline: bool = True, scenarios: tuple[Scenario, ...] = SCENARIOS
) -> EvalReport:
    report = EvalReport(mode="offline" if offline else "openai")
    for scenario in scenarios:
        with tempfile.TemporaryDirectory() as tmp:
            env = _build(offline, Path(tmp), scenario in _FILE_BACKED)
            try:
                rid = _book(env)
                if rid is None:
                    result = ScenarioResult(scenario.__name__, {"booking completed": False})
                else:
                    result = scenario(env, rid)
                result.admin_llm_calls = env.agent.llm_calls
            except Exception as exc:  # a crash is a failed scenario, not a crashed report
                result = ScenarioResult(
                    scenario.__name__, {"ran without error": False}, f"error: {type(exc).__name__}"
                )
            finally:
                env.close()
        if not result.detail:
            failed = result.failed_checks
            result.detail = "; ".join(f"FAILED: {c}" for c in failed) or "; ".join(result.checks)
        report.results.append(result)
    return report


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1000:.1f} ms"


def render_markdown(report: EvalReport) -> str:
    mode = "offline (scripted LLMs)" if report.mode == "offline" else "openai (real LLM)"
    ok_checks, all_checks = report.checks
    lines = [
        "# Stage 2 evaluation report (human-in-the-loop)",
        "",
        f"> Generated by `eval/run_hitl_eval.py` at {report.generated_at} (UTC).",
        f"> **Mode: {mode}** · console notifier · in-memory SQLite + `InMemorySaver`, "
        "except the restart scenario (SQLite files + `SqliteSaver`).",
        "",
        f"**{report.passed}/{len(report.results)} scenarios passed "
        f"({ok_checks}/{all_checks} checks).**",
        "",
        "| Scenario | Result | Checks | Admin LLM calls | Admin agent tools | "
        "Decision -> notice | Checked |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report.results:
        ok = sum(r.checks.values())
        tools = ", ".join(r.tools) or "-"
        lines.append(
            f"| {r.name} | {'pass' if r.passed else 'FAIL'} | {ok}/{len(r.checks)} | "
            f"{r.admin_llm_calls} | {tools} | {_ms(r.latency_s)} | {r.detail} |"
        )
    total_calls = sum(r.admin_llm_calls for r in report.results)
    lines += [
        "",
        f"Admin-agent LLM calls in total: {total_calls}. Free-text admin messages go "
        "through the tool-calling loop; explicit commands (`approve 7`, `confirm 7`), "
        "buttons and REST decisions use no LLM.",
        "",
        f"Decision-to-notice time (in process, measured from the decision being stored "
        f"to the notice text; excludes the REPL poll interval and LLM latency): "
        f"p50 {_ms(report.latency(0.5))}, p95 {_ms(report.latency(0.95))}.",
        "",
    ]
    return "\n".join(lines)
