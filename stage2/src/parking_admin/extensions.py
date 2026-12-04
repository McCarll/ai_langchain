"""Extension hook of the admin process (used by stage 3, optional for stage 2).

An extension reacts to the single decision funnel (``AdminService.decide``) and runs
periodic work in the worker loop without subclassing or copying ``AdminService``.

Contract:

* ``on_decision`` is called *after* the decision was committed to the database, for
  newly applied decisions and for idempotent replays (``result.applied is False``),
  so a lost side effect can heal on a repeated decision. It must be quick (no
  network calls: queue the work and do it in ``tick``).
* ``tick`` runs once per worker round, after dispatch and sweep.
* ``health`` returns ``{"degraded": bool, ...}``; any degraded extension turns the
  service's public health into ``degraded``. Details are only shown behind the key.
* Exceptions raised by an extension are logged (type only) and never break or roll
  back a decision, nor stop the worker.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from parking_bot.db import DecisionResult, ReservationRecord


@runtime_checkable
class AdminExtension(Protocol):
    name: str

    def on_decision(self, record: ReservationRecord, result: DecisionResult) -> None: ...

    def tick(self) -> None: ...

    def health(self) -> dict: ...
