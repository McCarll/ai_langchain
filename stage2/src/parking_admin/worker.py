"""Background worker of the admin process.

* loop thread: every ``admin_sweep_interval_s`` dispatch queued requests, sweep
  (reminders, timeouts, auto-reject) and run one round of the extensions (stage 3);
* inbound thread (only with an ``InboundSource``, e.g. Telegram long polling): turns
  admin replies into decisions (buttons) or agent interpretations (free text).

Exceptions are logged and never stop a loop. Inbound replies are at most once
(Telegram's update offset is acknowledged when fetched), so a reply whose handling
fails is answered with "please send it again" instead of being lost silently.
"""

from __future__ import annotations

import logging
import threading

from parking_bot.db import ReservationExpiredError, ReservationNotFoundError, ReservationStateError

from parking_admin.models import AdminDecision
from parking_admin.notifier import AdminReply, InboundSource, NotifierError
from parking_admin.service import AdminService

logger = logging.getLogger(__name__)
INBOUND_ERROR_BACKOFF_S = 5.0


class Worker:
    def __init__(
        self,
        service: AdminService,
        *,
        interval_s: float,
        inbound: InboundSource | None = None,
    ) -> None:
        self.service = service
        self.interval_s = interval_s
        self.inbound = inbound
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------ one round
    def run_once(self) -> None:
        for step in (
            self.service.dispatch_queued,
            self.service.sweep,
            self.service.tick_extensions,
        ):
            try:
                step()
            except Exception:
                logger.exception("Worker step %s failed", step.__name__)

    def poll_inbound_once(self) -> int:
        if self.inbound is None:
            return 0
        replies = self.inbound.poll_once()
        for reply in replies:
            try:
                self.handle_reply(reply)
            except Exception as exc:
                # type only: exception texts may contain customer data
                logger.error("Handling an admin reply failed: %s", type(exc).__name__)
                self._tell_admin(
                    "Sorry, I could not process your last message (internal error); "
                    "nothing was recorded. Please send it again."
                )
        return len(replies)

    def _tell_admin(self, text: str) -> None:
        try:
            self.service.notifier.send_text(text)
        except NotifierError as exc:
            logger.warning("Could not reach the admin channel: %s", exc)

    def handle_reply(self, reply: AdminReply) -> None:
        notifier = self.service.notifier
        if reply.kind == "button" and reply.reservation_id is not None and reply.decision:
            rid = reply.reservation_id
            try:
                result = self.service.decide(
                    AdminDecision(
                        reservation_id=rid,
                        decision=reply.decision,
                        decided_by=reply.sender[:64],
                        source="telegram",
                    )
                )
            except ReservationNotFoundError:
                notifier.send_text(f"Request #{rid} does not exist.")
            except ReservationStateError as exc:
                notifier.send_text(f"Request #{rid} is already {exc.current}.")
            except ReservationExpiredError:
                notifier.send_text(f"Request #{rid} has already ended; it cannot be approved.")
            else:
                if not result.applied:
                    notifier.send_text(f"Request #{rid} was already {result.record.status}.")
            return
        answer = self.service.handle_admin_text(
            reply.text, sender=reply.sender[:64], source="telegram"
        )
        notifier.send_text(answer.reply)

    # ----------------------------------------------------------- threading
    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_once()
            self._stop.wait(self.interval_s)

    def _inbound_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_inbound_once()
            except NotifierError as exc:
                logger.warning("Polling admin replies failed: %s", exc)
                self._stop.wait(INBOUND_ERROR_BACKOFF_S)
            except Exception:
                logger.exception("Polling admin replies failed")
                self._stop.wait(INBOUND_ERROR_BACKOFF_S)

    def start(self) -> None:
        if self._threads:
            return
        self._stop.clear()
        targets = [self._loop] + ([self._inbound_loop] if self.inbound is not None else [])
        for target in targets:
            thread = threading.Thread(target=target, name=f"admin-{target.__name__}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout)
        self._threads.clear()
