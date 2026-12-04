"""LangChain tools of the admin agent.

* ``build_agent_tools``: what the **LLM** may call while it handles a free-text admin
  message: two read tools and ``propose_decision``, which validates the request and
  records a *proposal* only. Nothing the LLM does changes a reservation.
* ``build_admin_tools``: the same read tools plus ``record_decision``; executed by
  ``AdminService`` for explicit admin commands (``approve 7``, ``confirm 7``).

Tools return plain JSON-serialisable dicts; customer fields are minimised
(``ReservationView``: last name reduced to an initial unless configured otherwise).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from langchain_core.tools import BaseTool, StructuredTool
from parking_bot.db import (
    ReservationExpiredError,
    ReservationNotFoundError,
    ReservationStateError,
    ReservationStatus,
)

from parking_admin.admin_agent import MODIFY_RE
from parking_admin.models import AdminDecision, DecisionProposal, DecisionSource
from parking_admin.sanitize import clean_field

if TYPE_CHECKING:
    from parking_admin.service import AdminService


def _read_tools(service: AdminService) -> list[BaseTool]:
    def list_pending_requests() -> list[dict]:
        """List reservation requests waiting for an administrator decision, oldest first."""
        return [view.model_dump(mode="json") for view in service.pending()]

    def get_reservation_request(reservation_id: int) -> dict:
        """Show one reservation request by id."""
        view = service.get_view(reservation_id)
        if view is None:
            return {"ok": False, "error": f"reservation {reservation_id} not found"}
        return {"ok": True, "reservation": view.model_dump(mode="json")}

    return [
        StructuredTool.from_function(list_pending_requests),
        StructuredTool.from_function(get_reservation_request),
    ]


def build_admin_tools(
    service: AdminService, *, decided_by: str = "agent", source: DecisionSource = "agent"
) -> list[BaseTool]:
    def record_decision(
        reservation_id: int, decision: Literal["approve", "reject"], reason: str | None = None
    ) -> dict:
        """Approve or reject a pending reservation request (idempotent)."""
        try:
            result = service.decide(
                AdminDecision(
                    reservation_id=reservation_id,
                    decision=decision,
                    reason=reason,
                    decided_by=decided_by,
                    source=source,
                )
            )
        except ReservationNotFoundError:
            return {"ok": False, "error": f"reservation {reservation_id} not found"}
        except ReservationStateError as exc:
            return {"ok": False, "error": f"reservation {reservation_id} {exc.describe()}"}
        except ReservationExpiredError:
            return {"ok": False, "error": f"reservation {reservation_id} has already ended"}
        return {"ok": True, "applied": result.applied, "status": result.record.status}

    return [*_read_tools(service), StructuredTool.from_function(record_decision)]


def build_agent_tools(
    service: AdminService,
    *,
    admin_text: str,
    proposed_by: str,
    on_proposal: Callable[[DecisionProposal], None],
) -> list[BaseTool]:
    def propose_decision(
        reservation_id: int, decision: Literal["approve", "reject"], reason: str | None = None
    ) -> dict:
        """Prepare approving or rejecting one pending request. Does NOT record it: the
        administrator must confirm with 'confirm <id>'. Put a stated reason into reason."""
        record = service.admin_repo.get(reservation_id)
        if record is None:
            return {"ok": False, "error": f"reservation {reservation_id} not found"}
        if record.status != ReservationStatus.PENDING.value:
            return {"ok": False, "error": f"reservation {reservation_id} is {record.status}"}
        if decision == "approve" and MODIFY_RE.search(admin_text):
            return {
                "ok": False,
                "error": "approvals with changes or conditions are not supported",
            }
        cleaned = clean_field(reason, max_len=200).rstrip(" .") if reason else None
        on_proposal(
            DecisionProposal(
                reservation_id=reservation_id,
                decision=decision,
                reason=cleaned or None,
                proposed_by=proposed_by[:64],
                proposed_at=service.clock(),
            )
        )
        return {
            "ok": True,
            "recorded": False,
            "next_step": f"the administrator must reply 'confirm {reservation_id}'",
        }

    return [*_read_tools(service), StructuredTool.from_function(propose_decision)]
