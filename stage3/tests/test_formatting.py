from datetime import datetime

import pytest

from parking_mcp.formatting import (
    FIELD_COUNT,
    FormatError,
    clean_text,
    escape_field,
    format_approval,
    format_line,
    format_period,
    parse_line,
)
from tests.helpers import BERLIN, EXAMPLE_LINE, entry

HOSTILE = [
    "Eve | X\nMallory | ZZ-999 | 2030-01-01 00:00 - 2030-01-01 01:00 | now",
    "a\r\nb",
    "tab\there",
    "nl\N{LINE SEPARATOR}sep\N{PARAGRAPH SEPARATOR}x",
    "zero\N{ZERO WIDTH SPACE}width\N{ZERO WIDTH JOINER}",
    "bidi \N{RIGHT-TO-LEFT OVERRIDE}evil\N{POP DIRECTIONAL FORMATTING}",
    "nul\x00bell\x07esc\x1b[31m",
    "c1\x85\x9b",
    "back\\slash\\",
    "\\| pre-escaped \\\\|",
    "=SUM(A1:A9)",
    "+cmd",
    "-1",
    "@import",
    "| | |",
    "\N{FULLWIDTH VERTICAL LINE} fullwidth pipe",
]


def test_exact_line_for_the_example():
    assert format_line(entry(), "Europe/Berlin") == EXAMPLE_LINE
    assert parse_line(EXAMPLE_LINE + "\n") == (
        "John Smith",
        "AB-123-CD",
        "2030-01-08 09:00 - 2030-01-08 17:00",
        "2030-01-07 10:05:12+01:00",
    )


def test_pipe_and_backslash_escaped_and_round_trip():
    line = format_line(entry(name="Evil | X \\ Y"), BERLIN)
    assert line.startswith("Evil \\| X \\\\ Y | AB-123-CD | ")
    assert parse_line(line)[0] == "Evil | X \\ Y"


def test_newlines_and_invisible_characters_never_create_lines():
    line = format_line(entry(name="Eve\nMallory\r\x00\N{ZERO WIDTH SPACE}"), BERLIN)
    assert "\n" not in line and "\r" not in line and "\x00" not in line
    assert parse_line(line)[0] == "Eve Mallory"


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
def test_formula_prefix_is_neutralised(prefix):
    assert clean_text(f"{prefix}HYPERLINK()", 100) == f"'{prefix}HYPERLINK()"
    line = format_line(entry(plate=f"{prefix}1"), BERLIN)
    assert parse_line(line)[1] == f"'{prefix}1"


def test_truncation_happens_before_escaping():
    name = "|" * 300
    field = parse_line(format_line(entry(name=name[:200]), BERLIN))[0]
    assert len(field) == 100 and field.endswith("\N{HORIZONTAL ELLIPSIS}")
    assert set(field[:-1]) == {"|"}  # never a dangling backslash


def test_unicode_is_nfkc_normalised():
    assert clean_text("\N{LATIN SMALL LIGATURE FI}le \N{FULLWIDTH LATIN CAPITAL LETTER A}", 50) == (
        "file A"
    )


def test_approval_offset_follows_dst():
    assert format_approval(datetime(2030, 1, 7, 10, 5, tzinfo=BERLIN), BERLIN).endswith("+01:00")
    assert format_approval(datetime(2030, 7, 7, 10, 5, tzinfo=BERLIN), BERLIN).endswith("+02:00")


def test_other_offsets_are_converted_to_car_park_time():
    from datetime import UTC

    utc_start = datetime(2030, 1, 8, 8, 0, tzinfo=UTC)
    utc_end = datetime(2030, 1, 8, 16, 0, tzinfo=UTC)
    assert format_period(utc_start, utc_end, BERLIN) == "2030-01-08 09:00 - 2030-01-08 17:00"


def test_structural_errors():
    with pytest.raises(FormatError):
        format_period(datetime(2030, 1, 8, 9), datetime(2030, 1, 8, 10), BERLIN)
    with pytest.raises(FormatError):
        format_approval(datetime(2030, 1, 8, 9), BERLIN)
    with pytest.raises(FormatError):
        format_period(entry().period_end, entry().period_start, BERLIN)
    with pytest.raises(FormatError, match="empty"):
        format_line(entry(name="\N{ZERO WIDTH SPACE}\n "), BERLIN)


def test_escape_field_is_minimal():
    assert escape_field("plain") == "plain"
    assert escape_field("a|b\\c") == "a\\|b\\\\c"


@pytest.mark.parametrize("hostile", HOSTILE)
def test_hostile_strings_always_give_exactly_four_inert_fields(hostile):
    line = format_line(entry(name=hostile, plate=hostile[:60]), BERLIN)
    fields = parse_line(line)
    assert len(fields) == FIELD_COUNT
    assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in line)
    assert "\N{RIGHT-TO-LEFT OVERRIDE}" not in line and "\N{ZERO WIDTH SPACE}" not in line
    assert "\N{LINE SEPARATOR}" not in line
    assert fields[2] == "2030-01-08 09:00 - 2030-01-08 17:00"


def test_server_prints_times_as_sent_without_its_own_zone():
    """Review m3: no conversion into the server's TIMEZONE (``zone=None``)."""
    from zoneinfo import ZoneInfo

    london = ZoneInfo("Europe/London")
    sent = entry(
        period_start=datetime(2030, 1, 8, 9, 0, tzinfo=london),
        period_end=datetime(2030, 1, 8, 17, 0, tzinfo=london),
        approved_at=datetime(2030, 1, 7, 10, 5, 12, tzinfo=london),
    )
    assert format_line(sent) == (
        "John Smith | AB-123-CD | 2030-01-08 09:00 - 2030-01-08 17:00 | 2030-01-07 10:05:12+00:00"
    )
    assert format_line(entry()) == EXAMPLE_LINE
