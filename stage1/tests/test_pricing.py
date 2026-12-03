from datetime import datetime, timedelta

import pytest

from parking_bot.pricing import Tariff, estimate_price

TARIFF = Tariff("standard", hourly=3.5, daily=28.0)
START = datetime(2030, 1, 7, 9, 0)


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (timedelta(minutes=30), 3.5),  # started hour
        (timedelta(hours=2, minutes=1), 10.5),  # 3 started hours
        (timedelta(hours=10), 28.0),  # capped at daily maximum
        (timedelta(days=1), 28.0),
        (timedelta(days=2, hours=1), 59.5),  # 2 days + 1 hour
    ],
)
def test_estimate_price(duration, expected):
    assert estimate_price(TARIFF, START, START + duration) == expected


def test_estimate_price_rejects_invalid_period():
    with pytest.raises(ValueError):
        estimate_price(TARIFF, START, START)
