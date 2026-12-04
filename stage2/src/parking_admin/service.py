"""``AdminService``: the bridge between the customer chatbot and the administrator.

Agent 1 (chatbot) and agent 2 (admin agent) never call each other: the chatbot queues
an escalation in the shared database; this service dispatches it to a notifier,
records the decision atomically, and the chat process picks the decision up from the
database and resumes its paused graph.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from langchain_core.language_models import BaseChatModel
from parking_bot.db import (
    DecisionResult,
    ParkingRepository,
    ReservationAdminRepository,
    ReservationNotFoundError,
    ReservationRecord,
    ReservationStateError,
    ReservationStatus,
    SpaceType,
)
from parking_bot.pricing import estimate_price
from parking_bot.reservation import Clock

from parking_admin import __version__
from parking_admin.admin_agent import AdminAgent, looks_like_decision, parse_command
from parking_admin.admin_agent_tools import build_admin_tools, build_agent_tools
from parking_admin.config import AdminSettings
from parking_admin.extensions import AdminExtension
from parking_admin.messages import format_period
from parking_admin.models import (
    AdminDecision,
    AdminIntent,
    DecisionProposal,
    DecisionSource,
    ReservationView,
)
from parking_admin.notifier import Notifier, NotifierError
from parking_admin.sanitize import display_name, redact_secrets
from parking_admin.store import FAILED, EscalationStore

logger = logging.getLogger(__name__)

HELP_TEXT = (
    'Reply "approve <id>" or "reject <id> <reason>", "list" for pending requests, or '
    'just ask in your own words; decisions I prepare need "confirm <id>".'
)
AUTO_REJECT_REASON = "No administrator response"


@dataclass(frozen=True, slots=True)
class SweepReport:
    reminded: list[int] = field(default_factory=list)
    timed_out: list[int] = field(default_factory=list)
    auto_rejected: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TextReply:
    reply: str
    intent: AdminIntent
    #: True/False: a decision was recorded / refused; None: no decision attempted
    applied: bool | None = None
    proposals: list[DecisionProposal] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)


def to_view(
    record: ReservationRecord, now: datetime, *, full_name: bool = False
) -> ReservationView:
    age = None if record.created_at is None else int((now - record.created_at).total_seconds())
    return ReservationView(
        id=record.id,
        name=display_name(record.first_name, record.last_name, full=full_name),
        car_plate=record.car_plate,
        space_id=record.space_id,
        space_type=record.space_type,
        start=record.start,
        end=record.end,
        status=record.status,
        created_at=record.created_at,
        age_s=age,
        decided_at=record.decided_at,
        decided_by=record.decided_by,
        reason=record.reason,
        notified=record.user_notified_at is not None,
    )


class AdminService:
    def __init__(
        self,
        *,
        admin_repo: ReservationAdminRepository,
        repo: ParkingRepository,
        store: EscalationStore,
        notifier: Notifier,
        agent: AdminAgent,
        settings: AdminSettings,
        clock: Clock,
        extensions: Sequence[AdminExtension] = (),
    ) -> None:
        self.admin_repo = admin_repo
        self.repo = repo
        self.store = store
        self.notifier = notifier
        self.agent = agent
        self.settings = settings
        self.clock = clock
        #: hooks called after every committed decision and on every worker round
        #: (stage 3 appends its exporter here); see ``parking_admin.extensions``
        self.extensions: list[AdminExtension] = list(extensions)
        self._secrets = [
            s.get_secret_value()
            for s in (settings.telegram_bot_token, settings.admin_api_key)
            if s is not None
        ]
        #: agent proposals waiting for "confirm <id>" (in memory: one admin process)
        self._proposals: dict[int, DecisionProposal] = {}
        self._proposals_lock = threading.Lock()

    # ----------------------------------------------------------------- views
    def view(self, record: ReservationRecord) -> ReservationView:
        return to_view(record, self.clock(), full_name=self.settings.admin_include_full_name)

    def pending(self) -> list[ReservationView]:
        return [self.view(r) for r in self.admin_repo.list_by_status(ReservationStatus.PENDING)]

    def get_view(self, reservation_id: int) -> ReservationView | None:
        record = self.admin_repo.get(reservation_id)
        return None if record is None else self.view(record)

    # -------------------------------------------------------------- dispatch
    def _price(self, record: ReservationRecord) -> str | None:
        tariff = self.repo.get_tariff(SpaceType(record.space_type))
        if tariff is None:
            return None
        return f"{estimate_price(tariff, record.start, record.end):.2f} {tariff.currency}"

    def _free_spaces(self, record: ReservationRecord) -> int | None:
        return self.repo.count_available(record.start, record.end).get(record.space_type)

    def dispatch_queued(self) -> int:
        """Send queued approval requests; returns the number sent. Safe to call often."""
        sent = 0
        now = self.clock()
        for escalation in self.store.claim_queued(now):
            rid = escalation.reservation_id
            record = self.admin_repo.get(rid)
            if record is None or record.status != ReservationStatus.PENDING.value:
                self.store.mark_sent(rid, "skipped", None, now)  # decided before sending
                continue
            message = self.agent.compose_request(
                record, free_spaces=self._free_spaces(record), price=self._price(record)
            )
            try:
                receipt = self.notifier.send_request(message)
            except Exception as exc:  # NotifierError or an unexpected bug: retry later
                error = redact_secrets(f"{type(exc).__name__}: {exc}", self._secrets)
                status = self.store.mark_failed(
                    rid,
                    error,
                    now,
                    max_attempts=self.settings.admin_max_send_attempts,
                    max_backoff_s=self.settings.admin_retry_max_backoff_s,
                )
                if status == FAILED:
                    logger.error(
                        "Request #%d still not delivered to the admin channel after %d "
                        "attempts (%s); retrying every %d s",
                        rid,
                        escalation.attempts + 1,
                        error,
                        self.settings.admin_retry_max_backoff_s,
                    )
                else:
                    logger.warning("Sending request #%d failed (%s); will retry", rid, error)
                continue
            self.store.mark_sent(rid, receipt.channel, receipt.external_id, now)
            sent += 1
        return sent

    def resend(self, reservation_id: int) -> None:
        record = self.admin_repo.get(reservation_id)
        if record is None:
            raise ReservationNotFoundError(f"reservation {reservation_id} not found")
        if record.status != ReservationStatus.PENDING.value:
            raise ReservationStateError(record.status)
        if not self.store.requeue(reservation_id):
            self.store.enqueue(reservation_id, record.thread_id, self.clock())

    # -------------------------------------------------------------- decisions
    def decide(self, decision: AdminDecision) -> DecisionResult:
        """Record a decision (atomic, idempotent). Domain errors propagate unchanged."""
        status = (
            ReservationStatus.APPROVED
            if decision.decision == "approve"
            else ReservationStatus.REJECTED
        )
        result = self.admin_repo.decide(
            decision.reservation_id,
            status,
            decided_by=decision.decided_by,
            reason=decision.reason,
            now=self.clock(),
        )
        # The decision is committed: extensions run for applied decisions and for
        # replays (so a lost side effect heals) and can never undo or break it.
        for extension in self.extensions:
            try:
                extension.on_decision(result.record, result)
            except Exception as exc:
                logger.error(
                    "Extension %s failed on the decision of #%d: %s",
                    getattr(extension, "name", "?"),
                    decision.reservation_id,
                    type(exc).__name__,  # type only: texts may contain customer data
                )
        if result.applied:
            logger.info(
                "Request #%d %s via %s", decision.reservation_id, status.value, decision.source
            )
            escalation = self.store.get(decision.reservation_id)
            text = f"Request #{decision.reservation_id} {status.value} ({decision.decided_by})."
            try:
                self.notifier.mark_decided(escalation.external_id if escalation else None, text)
            except NotifierError as exc:
                logger.warning("Could not confirm the decision on the admin channel: %s", exc)
        return result

    # ----------------------------------------------------------------- sweep
    def sweep(self) -> SweepReport:
        """Reminders, user-side timeouts and optional auto-reject. Idempotent."""
        now = self.clock()
        report = SweepReport()
        for esc in self.store.list_for_reminder(now, self.settings.admin_reminder_after_s):
            record = self.admin_repo.get(esc.reservation_id)
            if not self.store.mark_reminded(esc.reservation_id, now):
                continue
            if record is not None and record.status == ReservationStatus.PENDING.value:
                minutes = int((now - esc.queued_at).total_seconds() // 60)
                self._send_text(
                    f"Reminder: request #{record.id} has been waiting {minutes} min for a "
                    f"decision. {HELP_TEXT}"
                )
                report.reminded.append(record.id)
        timeout_s = self.settings.admin_decision_timeout_s
        for esc in self.store.list_timed_out_candidates(now, timeout_s):
            record = self.admin_repo.get(esc.reservation_id)
            if self.store.mark_timed_out(esc.reservation_id, now) and (
                record is not None and record.status == ReservationStatus.PENDING.value
            ):
                report.timed_out.append(record.id)
        auto_s = self.settings.admin_auto_reject_after_s
        if auto_s > 0:
            cutoff = now - timedelta(seconds=auto_s)
            for record in self.admin_repo.list_by_status(ReservationStatus.PENDING, limit=1000):
                queued = self.store.get(record.id)
                if queued is None or queued.queued_at > cutoff:
                    continue
                try:
                    self.decide(
                        AdminDecision(
                            reservation_id=record.id,
                            decision="reject",
                            reason=AUTO_REJECT_REASON,
                            decided_by="system:timeout",
                            source="system",
                        )
                    )
                except ReservationStateError:  # a human decided in the meantime
                    continue
                report.auto_rejected.append(record.id)
        return report

    def tick_extensions(self) -> None:
        """One periodic round of every extension (called by the worker)."""
        for extension in self.extensions:
            try:
                extension.tick()
            except Exception as exc:
                logger.error(
                    "Extension %s tick failed: %s",
                    getattr(extension, "name", "?"),
                    type(exc).__name__,
                )

    def _extension_health(self) -> dict[str, dict]:
        details: dict[str, dict] = {}
        for extension in self.extensions:
            name = getattr(extension, "name", type(extension).__name__)
            try:
                details[name] = dict(extension.health())
            except Exception as exc:
                details[name] = {"degraded": True, "error": type(exc).__name__}
        return details

    def _send_text(self, text: str) -> None:
        try:
            self.notifier.send_text(text)
        except NotifierError as exc:
            logger.warning("Admin notification failed: %s", exc)

    # ------------------------------------------------------- admin messages
    def handle_admin_text(
        self, text: str, *, sender: str, source: DecisionSource = "agent"
    ) -> TextReply:
        """Answer one administrator message (agent 2).

        Explicit commands are executed deterministically through the admin tools;
        free text goes to the LLM tool-calling agent, which can only *propose* a
        decision. Without an LLM, free text gets the help text.
        """
        command = parse_command(text)
        if command is not None:
            return self._run_command(command, sender=sender, source=source)
        if not self.agent.has_llm:
            note = (
                f"I only record decisions that name the request, e.g. {self._example_command()}."
                if looks_like_decision(text)
                else "I did not understand that."
            )
            return TextReply(f"{note} {HELP_TEXT}", AdminIntent(action="unclear", note=note))
        return self._run_agent(text, sender=sender)

    def _example_command(self) -> str:
        pending = self.admin_repo.list_by_status(ReservationStatus.PENDING, limit=1)
        rid = pending[0].id if pending else 7
        return f'"approve {rid}" or "reject {rid} <reason>"'

    def _run_command(
        self, intent: AdminIntent, *, sender: str, source: DecisionSource
    ) -> TextReply:
        tools = {t.name: t for t in build_admin_tools(self, decided_by=sender, source=source)}
        if intent.action == "list":
            views = tools["list_pending_requests"].invoke({})
            if not views:
                return TextReply("No requests are waiting for a decision.", intent)
            lines = [
                f"#{v['id']} {v['name']}, car {v['car_plate']}, {v['space_id']}, "
                f"{v['start']} - {v['end']}"
                for v in views
            ]
            return TextReply("Pending requests:\n" + "\n".join(lines), intent)
        if intent.action == "help":
            return TextReply(HELP_TEXT, intent)
        return self._decide_command(intent, tools)

    def _decide_command(self, intent: AdminIntent, tools: dict) -> TextReply:
        rid = intent.reservation_id
        assert rid is not None  # every deciding command names the request
        decision, reason = intent.action, intent.reason
        if intent.action == "confirm":
            proposal = self._take_proposal(rid)
            if proposal is None:
                note = (
                    f"There is no prepared decision for #{rid} (or it expired). "
                    f'Reply "approve {rid}" or "reject {rid} <reason>".'
                )
                return TextReply(note, intent.model_copy(update={"note": note}), applied=False)
            decision, reason = proposal.decision, proposal.reason
        else:
            self._take_proposal(rid)  # an explicit command supersedes a proposal
        result = tools["record_decision"].invoke(
            {"reservation_id": rid, "decision": decision, "reason": reason}
        )
        if not result["ok"]:
            return TextReply(f"Not recorded: {result['error']}.", intent, applied=False)
        status = result["status"]
        if not result["applied"]:
            return TextReply(f"Request #{rid} was already {status}.", intent, applied=False)
        return TextReply(f"Request #{rid} {status}.", intent, applied=True)

    def _run_agent(self, text: str, *, sender: str) -> TextReply:
        proposals: list[DecisionProposal] = []
        tools = build_agent_tools(
            self, admin_text=text, proposed_by=sender, on_proposal=proposals.append
        )
        run = self.agent.run(text, tools)
        intent = AdminIntent(action="agent")
        if run.failed:
            note = "Sorry, I could not process that message right now."
            return TextReply(
                f"{note} {HELP_TEXT}",
                intent.model_copy(update={"note": note}),
                tool_calls=run.tool_calls,
            )
        latest: dict[int, DecisionProposal] = {p.reservation_id: p for p in proposals}
        lines = [run.answer] if run.answer else []
        for proposal in latest.values():
            self._store_proposal(proposal)
            lines.append(self._proposal_line(proposal))
        if not lines:
            lines.append(HELP_TEXT)
        return TextReply(
            "\n".join(lines), intent, proposals=list(latest.values()), tool_calls=run.tool_calls
        )

    def _proposal_line(self, proposal: DecisionProposal) -> str:
        rid = proposal.reservation_id
        record = self.admin_repo.get(rid)
        what = f"#{rid}"
        if record is not None:
            name = display_name(
                record.first_name, record.last_name, full=self.settings.admin_include_full_name
            )
            what += f" ({name}, car {record.car_plate}, {format_period(record.start, record.end)})"
        verb = "APPROVE" if proposal.decision == "approve" else "REJECT"
        reason = f' with reason "{proposal.reason}"' if proposal.reason else ""
        minutes = max(1, self.settings.admin_proposal_ttl_s // 60)
        return (
            f"Prepared, NOT recorded yet: {verb} request {what}{reason}. "
            f'Reply "confirm {rid}" within {minutes} min to apply it.'
        )

    def _store_proposal(self, proposal: DecisionProposal) -> None:
        with self._proposals_lock:
            self._proposals[proposal.reservation_id] = proposal

    def _take_proposal(self, reservation_id: int) -> DecisionProposal | None:
        with self._proposals_lock:
            proposal = self._proposals.pop(reservation_id, None)
        if proposal is None:
            return None
        age = (self.clock() - proposal.proposed_at).total_seconds()
        return proposal if age <= self.settings.admin_proposal_ttl_s else None

    # ----------------------------------------------------------------- health
    def health(self) -> dict:
        """Public liveness + overall state (``degraded``: a request is not delivered)."""
        failed = self.store.counts().get(FAILED, 0)
        degraded = bool(failed) or any(
            details.get("degraded") for details in self._extension_health().values()
        )
        return {"status": "degraded" if degraded else "ok", "version": __version__}

    def health_details(self) -> dict:
        """Counts for authenticated callers (``GET /admin/health``)."""
        counts = self.store.counts()
        details = {
            **self.health(),
            "pending": len(self.admin_repo.list_by_status(ReservationStatus.PENDING, limit=1000)),
            "queued": counts.get("queued", 0),
            "sent": counts.get("sent", 0),
            "failed": counts.get(FAILED, 0),
            "notifier": self.notifier.name,
        }
        if self.extensions:
            details["extensions"] = self._extension_health()
        return details


def create_admin_service(
    settings: AdminSettings,
    *,
    notifier: Notifier | None = None,
    repository: ParkingRepository | None = None,
    clock: Clock | None = None,
    llm_factory: Callable[[AdminSettings], BaseChatModel] | None = None,
) -> tuple[AdminService, list[Callable[[], None]]]:
    """Wire the admin side from settings; returns the service and its closers."""
    from parking_bot.chatbot import create_repository
    from parking_bot.reservation import make_clock

    from parking_admin.chatbot import engine_of
    from parking_admin.notifier.factory import create_notifier

    closers: list[Callable[[], None]] = []
    if repository is None:
        repository = create_repository(settings)
        closers.append(repository.close)
    EscalationStore.ensure_schema(engine_of(repository))
    if notifier is None:
        notifier, notifier_close = create_notifier(settings)
        closers.append(notifier_close)
    llm = None
    if settings.admin_llm_enabled and settings.openai_api_key is not None:
        from parking_bot.llm import create_chat_model

        llm = (llm_factory or create_chat_model)(settings)
    service = AdminService(
        admin_repo=ReservationAdminRepository(repository.session_factory),
        repo=repository,
        store=EscalationStore(repository.session_factory),
        notifier=notifier,
        agent=AdminAgent(
            llm,
            full_name=settings.admin_include_full_name,
            max_rounds=settings.admin_agent_max_rounds,
        ),
        settings=settings,
        clock=clock or make_clock(settings.timezone),
    )
    return service, closers
