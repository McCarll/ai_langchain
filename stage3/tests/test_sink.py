import hashlib
import json
import stat
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from filelock import FileLock

from parking_mcp.formatting import HEADER, parse_line
from parking_mcp.sink import (
    ConflictError,
    IntegrityError,
    LockTimeoutError,
    ReservationFileSink,
    SinkError,
    StorageFullError,
)
from tests.helpers import BERLIN, EXAMPLE_LINE, entry


class CrashError(Exception):
    pass


def crash_at(point):
    def fault(where):
        if where == point:
            raise CrashError(where)

    return fault


@pytest.fixture
def path(tmp_path):
    return tmp_path / "exports" / "confirmed_reservations.txt"


def make(path, **kwargs):
    return ReservationFileSink(path, **kwargs)


def test_first_write_creates_private_file_and_journal(path):
    sink = make(path)
    assert sink.append(entry()) == "written"
    assert path.read_text() == EXAMPLE_LINE + "\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(sink.journal_path.stat().st_mode) == 0o600
    record = json.loads(sink.journal_path.read_text())
    assert record["id"] == 7 and record["off"] == 0 and record["len"] == len(EXAMPLE_LINE) + 1
    assert "John" not in sink.journal_path.read_text()  # the journal holds no customer data


def test_group_readable_mode(path):
    sink = make(path, mode=0o640)
    sink.append(entry())
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    with pytest.raises(SinkError, match="0600 or 0640"):
        make(path, mode=0o666)


def test_same_id_twice_is_a_duplicate(path):
    sink = make(path)
    assert sink.append(entry()) == "written"
    assert sink.append(entry()) == "duplicate"
    assert make(path).append(entry()) == "duplicate"  # a restarted server knows it too
    assert sink.lines() == [EXAMPLE_LINE]


def test_same_id_with_other_content_is_a_conflict(path):
    sink = make(path)
    sink.append(entry())
    with pytest.raises(ConflictError):
        sink.append(entry(name="Someone Else"))
    assert sink.lines() == [EXAMPLE_LINE]


def test_crash_after_intent_then_retry_writes_once(path):
    with pytest.raises(CrashError):
        make(path, fault=crash_at("after_intent")).append(entry())
    assert not path.exists() or path.read_text() == ""
    sink = make(path)
    assert sink.append(entry()) == "written"
    assert sink.lines() == [EXAMPLE_LINE]


def test_torn_write_is_truncated_and_retry_succeeds(path):
    first = make(path)
    first.append(entry(1, name="First Person"))
    with pytest.raises(CrashError):
        make(path, fault=crash_at("mid_write")).append(entry(2))
    torn = path.read_text()
    assert not torn.endswith("\n")  # half a line on disk
    sink = make(path)
    assert sink.append(entry(2)) == "written"
    lines = sink.lines()
    assert len(lines) == 2 and lines[1] == EXAMPLE_LINE
    assert all(len(parse_line(line)) == 4 for line in lines)
    assert sink.append(entry(2)) == "duplicate"


def test_crash_after_write_retry_is_duplicate(path):
    with pytest.raises(CrashError):
        make(path, fault=crash_at("after_write")).append(entry())
    sink = make(path)
    assert sink.append(entry()) == "duplicate"
    assert sink.lines() == [EXAMPLE_LINE]


def test_external_truncation_fails_closed(path):
    sink = make(path)
    sink.append(entry(1))
    sink.append(entry(2, name="Second Person"))
    path.write_text("")
    with pytest.raises(IntegrityError):
        sink.append(entry(3))
    with pytest.raises(IntegrityError):
        sink.check()


def test_tampered_last_line_fails_closed(path):
    sink = make(path)
    sink.append(entry())
    path.write_text(EXAMPLE_LINE.replace("John", "Jane") + "\n")
    with pytest.raises(IntegrityError, match="does not match"):
        sink.append(entry(8))


def test_foreign_comment_line_tolerated_and_missing_newline_repaired(path, caplog):
    sink = make(path)
    sink.append(entry(1))
    with path.open("a") as handle:
        handle.write("# checked by the operator")  # no trailing newline
    assert sink.append(entry(2, name="Second Person")) == "written"
    lines = sink.lines()
    assert lines[1] == "# checked by the operator"
    assert parse_line(lines[2])[0] == "Second Person"
    assert "foreign bytes" in caplog.text
    assert sink.append(entry(2, name="Second Person")) == "duplicate"


def test_symlink_and_directory_refused(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(SinkError, match="symbolic link"):
        make(link)
    with pytest.raises(SinkError, match="regular file"):
        make(tmp_path)


def test_symlink_swapped_in_later_is_not_followed(path, tmp_path):
    sink = make(path)
    sink.append(entry(1))
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n")
    path.unlink()
    path.symlink_to(victim)
    with pytest.raises((SinkError, OSError)):
        sink.append(entry(2))
    assert victim.read_text() == "keep\n"


def test_size_limit(path):
    sink = make(path, max_bytes=len(EXAMPLE_LINE) + 10)
    sink.append(entry(1))
    with pytest.raises(StorageFullError):
        sink.append(entry(2))


def test_header_written_once(path):
    sink = make(path, header=True)
    sink.append(entry(1))
    sink.append(entry(2, name="Second Person"))
    assert sink.lines()[0] == HEADER and len(sink.lines()) == 3
    assert make(path, header=True).append(entry(1)) == "duplicate"


def test_lock_timeout_when_another_process_holds_the_lock(path):
    sink = make(path, lock_timeout_s=0.2)
    sink.append(entry(1))
    other = FileLock(str(sink.lock_path))  # e.g. the server in another container
    with other, pytest.raises(LockTimeoutError):
        sink.append(entry(2))
    sink.check()  # a busy lock is not reported as a fault


def test_torn_journal_record_is_dropped(path):
    sink = make(path)
    sink.append(entry(1))
    with sink.journal_path.open("a") as handle:
        handle.write('{"v":1,"id":2,"of')  # crash while writing the intent
    fresh = make(path)
    assert fresh.append(entry(2, name="Second Person")) == "written"
    records = [json.loads(line) for line in fresh.journal_path.read_text().splitlines()]
    assert [r["id"] for r in records] == [1, 2]


def test_corrupt_journal_fails_closed(path):
    sink = make(path)
    sink.append(entry(1))
    sink.journal_path.write_text("not json\n" + sink.journal_path.read_text())
    with pytest.raises(IntegrityError, match="corrupt"):
        make(path).append(entry(2))


def test_check_reports_unwritable_directory(path):
    sink = make(path)
    sink.check()  # directory not created yet but creatable
    sink.append(entry())
    path.parent.chmod(0o500)
    try:
        with pytest.raises(SinkError, match="not writable"):
            sink.check()
    finally:
        path.parent.chmod(0o700)


def test_journal_replaced_externally_is_reloaded(path):
    sink = make(path)
    sink.append(entry(1))
    other = make(path)
    other.append(entry(2, name="Second Person"))  # another process appended
    assert sink.append(entry(2, name="Second Person")) == "duplicate"
    sink.close()


# ------------------------------------------------------------ review fixes (M1, M2)
def test_id_reused_after_database_reset_is_a_new_approval(path):
    """A recreated database restarts ids at 1: a *new* approval must not be a conflict."""
    sink = make(path)
    assert sink.append(entry(1)) == "written"
    reused = entry(1, name="New Customer", approved_at=datetime(2030, 2, 1, 9, 0, tzinfo=BERLIN))
    assert sink.append(reused) == "written"
    assert make(path).append(reused) == "duplicate"  # and retries of it are still harmless
    assert make(path).append(entry(1)) == "duplicate"
    assert len(sink.lines()) == 2


def test_same_approval_sent_with_another_offset_is_a_duplicate(path):
    """The key is the approval wall clock: a changed TIMEZONE setting never doubles a line."""
    sink = make(path)
    sink.append(entry())
    london = ZoneInfo("Europe/London")
    shifted = entry(
        period_start=datetime(2030, 1, 8, 9, 0, tzinfo=london),
        period_end=datetime(2030, 1, 8, 17, 0, tzinfo=london),
        approved_at=datetime(2030, 1, 7, 10, 5, 12, tzinfo=london),
    )
    assert sink.append(shifted) == "duplicate"
    assert sink.lines() == [EXAMPLE_LINE]


def test_legacy_v1_journal_is_still_honoured(path):
    path.parent.mkdir(parents=True)
    line = (EXAMPLE_LINE + "\n").encode()
    path.write_bytes(line)
    record = {"v": 1, "id": 7, "off": 0, "len": len(line), "pre": 0}
    record["sha"] = hashlib.sha256(line).hexdigest()
    (path.parent / (path.name + ".journal")).write_text(json.dumps(record) + "\n")
    sink = make(path)
    assert sink.append(entry()) == "duplicate"
    with pytest.raises(ConflictError):
        sink.append(entry(name="Someone Else"))


def test_rotate_archives_file_and_keeps_idempotency(path):
    sink = make(path)
    sink.append(entry(1))
    sink.append(entry(2, name="Second Person"))
    result = sink.rotate(now=datetime(2030, 3, 1, 12, 0, tzinfo=UTC))
    assert result.archive is not None and result.archive.name.endswith(".20300301T120000Z")
    assert len(result.archive.read_text().splitlines()) == 2
    assert result.lines == 2 and result.carried == 2
    assert stat.S_IMODE(result.archive.stat().st_mode) == 0o600
    assert not path.exists()
    assert sink.append(entry(2, name="Second Person")) == "duplicate"  # retry after rotation
    assert sink.append(entry(3, name="Third Person")) == "written"
    assert [parse_line(x)[0] for x in sink.lines()] == ["Third Person"]
    sink.check()
    again = make(path).rotate(now=datetime(2030, 3, 2, tzinfo=UTC))  # keys carried twice
    assert again.carried == 3
    assert make(path).append(entry(1)) == "duplicate"


def test_rotation_by_another_process_is_seen_by_a_running_server(path):
    server = make(path)
    server.append(entry(1))
    server.append(entry(2, name="Second Person"))
    make(path).rotate()  # e.g. `parking-mcp rotate-output` while the server runs
    assert server.append(entry(3, name="Third Person")) == "written"
    assert server.append(entry(1)) == "duplicate"
    assert len(server.lines()) == 1


@pytest.mark.parametrize("change", ["move", "delete", "truncate"])
def test_external_rotation_fails_closed_until_acknowledged(path, tmp_path, change):
    sink = make(path)
    sink.append(entry(1))
    sink.append(entry(2, name="Second Person"))
    if change == "move":
        path.rename(tmp_path / "archived.txt")  # logrotate without our command
    elif change == "delete":
        path.unlink()
    else:
        path.write_text("")
    with pytest.raises(IntegrityError):
        sink.append(entry(3))
    with pytest.raises(IntegrityError, match="rotate-output"):
        sink.rotate()  # refuses without the explicit acknowledgement
    result = sink.rotate(accept_external_change=True)
    # the last intent cannot be verified any more: it is not carried (a retry of it
    # writes it again rather than risking a lost line); earlier ones are
    assert result.carried == 1
    assert sink.append(entry(3, name="Third Person")) == "written"
    assert sink.append(entry(1)) == "duplicate"  # no duplicate line after the recovery
    assert len(sink.lines()) == 1


def test_rotate_nothing_to_do(path):
    result = make(path).rotate()
    assert result.archive is None and result.carried == 0
