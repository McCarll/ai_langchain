"""Price estimation: per started hour, capped at the daily rate per 24-hour block.

Money is handled as ``Decimal`` (never float) and rounded to cents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

_DAY = timedelta(days=1)
_CENT = Decimal("0.01")


def to_money(value: Decimal | float | int | str) -> Decimal:
    """Convert to a cent-quantised ``Decimal`` (floats via ``str`` to avoid binary noise)."""
    amount = value if isinstance(value, Decimal) else Decimal(str(value))
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True, slots=True)
class Tariff:
    space_type: str
    hourly: Decimal
    daily: Decimal
    currency: str = "EUR"

    def __post_init__(self) -> None:
        object.__setattr__(self, "hourly", to_money(self.hourly))
        object.__setattr__(self, "daily", to_money(self.daily))


def estimate_price(tariff: Tariff, start: datetime, end: datetime) -> Decimal:
    """Return the total price for parking between ``start`` and ``end``.

    Every full 24 h block costs ``daily``; the remainder costs ``hourly`` per
    started hour but never more than ``daily``.
    """
    if end <= start:
        raise ValueError("end must be after start")
    duration = end - start
    full_days, remainder = divmod(duration, _DAY)
    started_hours = math.ceil(remainder.total_seconds() / 3600)
    remainder_cost = min(started_hours * tariff.hourly, tariff.daily)
    return to_money(full_days * tariff.daily + remainder_cost)
