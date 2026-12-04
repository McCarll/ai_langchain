"""``ReservationExporter``: the stage 2 extension that exports approved reservations.

* ``on_decision`` (called by ``AdminService.decide`` after the commit): enqueue the
  reservation if it is approved - no network, the decision is never delayed;
* ``tick`` (every worker round): ``reconcile`` (enqueue human-approved rows missing
  from the outbox: heals a crash between the decision commit and the hook) then
  ``dispatch_once`` (claim due rows, build the entry from the database record, write
  it through the configured writer, record the outcome).

The LLM is not involved: the export is deterministic code that runs only for
decisions a human recorded. Customer data (full name, plate) is read from the
database record and never logged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from parking_admin.sanitize import redact_secrets
from parking_bot.db import (
    DecisionResult,
    ReservationAdminRepository,
    ReservationRecord,
    ReservationStatus,
)
from parking_bot.db.session import DEMO_THREAD_ID
from parking_bot.reservation import Clock

from parking_mcp.config import McpSettings
from parking_mcp.models import ErrorCode, ReservationEntry
from parking_mcp.outbox import FAILED, ExportStore
from parking_mcp.writers import DirectFileWriter, ReservationWriter, WriteError, writer_name

logger = logging.getLogger(__name__)
APPROVED = ReservationStatus.APPROVED.value


def is_exportable(record: ReservationRecord) -> bool:
    """Approved by a human decision (seed rows are approved without ``decided_at``)."""
    return (
        record.status == APPROVED
        and record.decided_at is not None
        and record.thread_id != DEMO_THREAD_ID
    )


class ReservationExporter:
    name = "mcp_export"

    def __init__(
        self,
        *,
        admin_repo: ReservationAdminRepository,
        store: ExportStore,
        writer: ReservationWriter,
        settings: McpSettings,
        clock: Clock,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self.admin_repo = admin_repo
        self.store = store
        self.writer = writer
        self.settings = settings
        self.clock = clock
        self.notify = notify
        self.zone = ZoneInfo(settings.timezone)
        self._secrets = [
            s.get_secret_value()
            for s in (settings.mcp_api_key, settings.mcp_api_key_previous)
            if s is not None
        ]

    # ------------------------------------------------------------- extension
    def on_decision(self, record: ReservationRecord, result: DecisionResult) -> None:
        if is_exportable(record) and self.store.enqueue(record.id, self.clock()):
            logger.info("Reservation #%d queued for the reservations file", record.id)

    def tick(self) -> None:
        self.reconcile()
        self.dispatch_once()

    def health(self) -> dict:
        counts = self.store.counts()
        details: dict = {
            "degraded": counts[FAILED] > 0,
            "writer": self.writer.name,
            **counts,
            "oldest_queued_s": self.store.oldest_queued_age(self.clock()),
        }
        if isinstance(self.writer, DirectFileWriter) and not self.writer.check():
            details |= {"degraded": True, "storage": "unavailable"}
        return details

    # ------------------------------------------------------------- reconcile
    def reconcile(self) -> int:
        """Enqueue approvals of the last ``MCP_RECONCILE_LOOKBACK_H`` hours not queued yet."""
        since = self.clock() - timedelta(hours=self.settings.mcp_reconcile_lookback_h)
        return self.backfill(since)

    def backfill(self, since: datetime) -> int:
        """Enqueue every human approval decided at/after ``since`` that is not queued."""
        queued = 0
        for rid in self.store.find_unexported(since):
            if self.store.enqueue(rid, self.clock()):
                queued += 1
                logger.warning("Reservation #%d was approved but not queued; queued now", rid)
        return queued

    # -------------------------------------------------------------- dispatch
    def build_entry(self, record: ReservationRecord) -> ReservationEntry:
        """DB times are naive car-park local time; the entry carries aware datetimes."""
        if record.decided_at is None:
            raise ValueError("the reservation has no decision time")
        return ReservationEntry(
            reservation_id=record.id,
            name=f"{record.first_name} {record.last_name}",
            car_number=record.car_plate,
            period_start=record.start.replace(tzinfo=self.zone),
            period_end=record.end.replace(tzinfo=self.zone),
            approved_at=record.decided_at.replace(tzinfo=self.zone),
        )

    def _fail(self, rid: int, previous: str, error: WriteError) -> None:
        text = redact_secrets(str(error), self._secrets)
        status = self.store.mark_failed(
            rid,
            text,
            self.clock(),
            max_attempts=self.settings.mcp_max_send_attempts,
            max_backoff_s=self.settings.admin_retry_max_backoff_s,
            permanent=error.permanent,
        )
        if status == FAILED and previous != FAILED:
            logger.error(
                "Reservation #%d could not be written to the reservations file (%s); "
                "retrying every %d s - check the MCP server (parking-mcp check)",
                rid,
                text,
                self.settings.admin_retry_max_backoff_s,
            )
        else:
            logger.warning("Writing reservation #%d failed (%s); will retry", rid, text)

    def dispatch_once(self) -> int:
        """Write the due rows (at most ``MCP_EXPORT_BATCH``); returns how many succeeded.

        Rows are claimed one at a time and the round stops at the first *transient*
        failure (server down, timeout ...): one tick then waits for at most one failing
        exchange (bounded by twice ``MCP_CLIENT_TIMEOUT_S``: handshake + call), so the
        stage 2 work in the same worker loop is not held up for longer.
        """
        done = 0
        for _ in range(self.settings.mcp_export_batch):
            claimed = self.store.claim_due(
                self.clock(), limit=1, lease_s=self.settings.mcp_send_lease_s
            )
            if not claimed:
                break
            outcome = self._export(claimed[0].reservation_id, claimed[0].status)
            if outcome is None:  # transient failure: try again next round
                break
            done += outcome
        return done

    def _export(self, rid: int, previous: str) -> int | None:
        """1 = written, 0 = skipped or permanently failed, None = transient failure."""
        record = self.admin_repo.get(rid)
        if record is None or not is_exportable(record):
            state = record.status if record is not None else "missing"
            self.store.mark_skipped(rid, f"reservation is {state}", self.clock())
            logger.warning("Reservation #%d is %s; not written", rid, state)
            return 0
        try:
            result = self.writer.write(self.build_entry(record))
        except ValueError:  # incl. pydantic ValidationError: the stored data is unusable
            error = WriteError(ErrorCode.INVALID_INPUT)
        except WriteError as exc:
            error = exc
        except Exception as exc:  # a bug must not stop the loop or lose the row
            error = WriteError(ErrorCode.INTERNAL, type(exc).__name__, permanent=False)
        else:
            self.store.mark_written(rid, result.outcome, writer_name(self.writer), self.clock())
            logger.info("Reservation #%d exported (%s)", rid, result.outcome)
            if self.notify is not None and result.outcome == "written":
                try:
                    self.notify(f"Reservation #{rid} saved to the reservations file.")
                except Exception as exc:  # best effort: never stop the round
                    logger.warning("Export notice for #%d failed: %s", rid, type(exc).__name__)
            return 1
        self._fail(rid, previous, error)
        return 0 if error.permanent else None

    def flush(self, *, max_rounds: int = 100) -> dict[str, int]:
        """Reconcile, then dispatch until nothing is due (CLI ``parking-mcp flush``)."""
        self.reconcile()
        for _ in range(max_rounds):
            before = self.store.counts()
            self.dispatch_once()
            if self.store.counts() == before:
                break
        return self.store.counts()

    def requeue(self, reservation_id: int) -> bool:
        return self.store.requeue(reservation_id)
