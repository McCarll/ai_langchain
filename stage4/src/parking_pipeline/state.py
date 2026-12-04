"""State of the pipeline graph: stage 2's ``HitlState`` plus the decision and recording.

Plain JSON-friendly values only (the SQLite checkpointer persists them); every new
key is optional (``total=False``), so a thread that started before a field existed
still loads.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from parking_admin.hitl_graph import HitlState

Decision = Literal["approved", "rejected", "timeout", "detached"]
RecordingStatus = Literal["written", "duplicate", "skipped", "deferred", "failed", "disabled"]
RecordVia = Literal["inline", "outbox", "disabled"]

DECISIONS: tuple[Decision, ...] = ("approved", "rejected", "timeout", "detached")
RECORDING_STATUSES: tuple[RecordingStatus, ...] = (
    "written",
    "duplicate",
    "skipped",
    "deferred",
    "failed",
    "disabled",
)
#: the line is in the reservations file (``duplicate``: it was there already)
STATUS_RECORDED = frozenset({"written", "duplicate"})
#: nothing more will happen for this reservation in the graph
STATUS_FINAL = frozenset({"written", "duplicate", "skipped", "disabled"})
#: the outbox (worker) still has to write it
STATUS_DEFERRED = frozenset({"deferred", "failed"})


class RecordingState(TypedDict, total=False):
    status: RecordingStatus
    reservation_id: int
    via: RecordVia
    #: True: this node's own write produced the final state; False: observed it in
    #: the outbox (the worker - or an earlier attempt - wrote it)
    wrote: bool
    #: generic ``ErrorCode`` value or exception type, never customer data
    error_code: str | None
    #: ISO time (application clock)
    at: str


class PipelineState(HitlState, total=False):  # type: ignore[call-arg]  # untyped base
    decision: Decision | None
    recording: RecordingState | None
