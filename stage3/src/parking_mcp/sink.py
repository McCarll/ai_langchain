"""Append-only reservations file with an intent journal: no lost, torn or duplicate lines.

``ReservationFileSink.append(entry)`` returns ``"written"`` or ``"duplicate"`` and is
safe for many threads (``threading.Lock``) and many processes or containers sharing
the volume (``filelock`` = OS file lock on ``<file>.lock``).

The line itself cannot carry the reservation id (the format is fixed), so a
write-ahead journal ``<file>.journal`` (JSON lines, fsync'd) records an *intent*
before every write::

    {"v": 2, "id": 7, "key": "2030-01-07T10:05:12", "fp": ..., "off": 212, "len": 84,
     "pre": 0, "sha": ...}

(``key`` = the approval time as wall clock, ``fp`` = SHA-256 fingerprint of the
structured fields, ``off``/``len`` = byte range of the write, ``pre`` = 1 when a
missing newline of a foreign edit was repaired first, ``sha`` = SHA-256 of the bytes).

Under the lock every append first *repairs* the last intent:

* file size >= its end -> committed (the hash of those bytes must match, otherwise
  ``IntegrityError``);
* its start <= size < its end -> a torn write (crash mid-write): truncated back;
* size < its start -> the file was truncated/moved/edited externally ->
  ``IntegrityError`` (fail closed; recovery: ``parking-mcp rotate-output
  --accept-external-change`` after the operator has looked).

An earlier intent counts as committed iff the next intent starts at or after its end.

Idempotency key = ``(reservation_id, approval wall clock)``: a stage 2 decision is a
compare-and-set that happens once per reservation, so the pair names one approval even
when the database is recreated and ids start again at 1 (a new approval with a reused
id is written as a new line). Same key + same fingerprint -> ``duplicate`` (no write:
retries after a crash are harmless); same key + other content -> ``ConflictError``
(never written). The key and the fingerprint ignore the UTC offset, so a changed
``TIMEZONE`` setting does not turn a retry into a second line. Journals of version 1
(keyed by id + line hash only) are still read.

``rotate()`` (``parking-mcp rotate-output``) archives file and journal under the lock
and starts a new journal that *carries* the committed keys (``{"v": 2, "carried": 1,
...}`` records without a byte range), so retries of archived approvals stay duplicates.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import stat
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from filelock import FileLock, Timeout

from parking_mcp.formatting import HEADER, format_line
from parking_mcp.models import ErrorCode, Outcome, ReservationEntry

logger = logging.getLogger(__name__)

JOURNAL_VERSION = 2
LEGACY_JOURNAL_VERSION = 1
FaultPoint = Literal["after_intent", "mid_write", "after_write"]
_OPEN_FLAGS = os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)


class SinkError(RuntimeError):
    """Base class; ``code`` is a generic ``ErrorCode`` (no customer data in messages)."""

    code: ErrorCode = ErrorCode.STORAGE


class ConflictError(SinkError):
    """The reservation id is already in the file with different content."""

    code = ErrorCode.CONFLICT


class IntegrityError(SinkError):
    """File and journal disagree (external truncation/edit): fail closed."""

    code = ErrorCode.INTEGRITY


class StorageFullError(SinkError):
    """``MCP_MAX_FILE_BYTES`` would be exceeded."""

    code = ErrorCode.STORAGE


class LockTimeoutError(SinkError):
    """Another writer held the file lock for longer than the lock timeout."""

    code = ErrorCode.BUSY


@dataclass(frozen=True, slots=True)
class Intent:
    """A journal record. ``carried`` records (from a rotation) have no byte range;
    ``key``/``fp`` are ``None`` for version 1 records (matched by id + line hash)."""

    id: int
    off: int
    len: int
    pre: int
    sha: str
    key: str | None = None
    fp: str | None = None
    carried: bool = False

    @property
    def end(self) -> int:
        return self.off + self.len

    def to_json(self) -> str:
        data: dict[str, int | str] = {"v": JOURNAL_VERSION, "id": self.id}
        if self.key is not None and self.fp is not None:
            data |= {"key": self.key, "fp": self.fp}
        if self.carried:
            data |= {"sha": self.sha, "carried": 1}
        else:
            data |= {"off": self.off, "len": self.len, "pre": self.pre, "sha": self.sha}
        return json.dumps(data, separators=(",", ":"))

    def as_carried(self) -> Intent:
        return Intent(self.id, 0, 0, 0, self.sha, self.key, self.fp, carried=True)


@dataclass(frozen=True, slots=True)
class RotationResult:
    """``archive``: where the old file went (``None``: there was no file)."""

    archive: Path | None
    lines: int
    carried: int


def approval_key(entry: ReservationEntry) -> str:
    """The approval time as wall clock (seconds): stable across ``TIMEZONE`` changes."""
    return entry.approved_at.replace(tzinfo=None).isoformat(timespec="seconds")


def fingerprint(entry: ReservationEntry) -> str:
    """SHA-256 over the structured fields as sent (wall clocks, no offsets)."""

    def wall(value: datetime) -> str:
        return value.replace(tzinfo=None).isoformat(timespec="seconds")

    fields = [
        entry.reservation_id,
        entry.name,
        entry.car_number,
        wall(entry.period_start),
        wall(entry.period_end),
        approval_key(entry),
    ]
    return _sha(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode())


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(directory: Path) -> None:
    with contextlib.suppress(OSError):  # not supported on every platform / filesystem
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class ReservationFileSink:
    def __init__(
        self,
        path: Path | str,
        *,
        mode: int = 0o600,
        max_bytes: int = 104_857_600,
        lock_timeout_s: float = 10.0,
        header: bool = False,
        fault: Callable[[FaultPoint], None] | None = None,
    ) -> None:
        raw = Path(path).expanduser()
        if raw.is_symlink():
            raise SinkError("the output file must not be a symbolic link")
        self.path = raw.parent.resolve() / raw.name
        if self.path.exists() and not self.path.is_file():
            raise SinkError("the output path is not a regular file")
        if mode not in {0o600, 0o640}:
            raise SinkError("file mode must be 0600 or 0640")
        self.journal_path = self.path.with_name(self.path.name + ".journal")
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.mode = mode
        self.max_bytes = max_bytes
        self.lock_timeout_s = lock_timeout_s
        self.header = header
        #: test hook simulating crashes at well-defined points
        self.fault = fault
        self._thread_lock = threading.Lock()
        self._file_lock: FileLock | None = None
        self._reset_cache()

    def _reset_cache(self) -> None:
        #: positional intents (with a byte range), in journal order
        self._journal: list[Intent] = []
        self._journal_size = 0  # bytes of complete journal lines parsed so far
        self._journal_identity: tuple[int, int] | None = None  # (st_dev, st_ino)
        #: committed approvals by (id, key); version 1 records by id
        self._by_key: dict[tuple[int, str], Intent] = {}
        self._legacy: dict[int, Intent] = {}
        self._ids: set[int] = set()
        self._decided = 0  # positional intents whose committed state is known

    # --------------------------------------------------------------- locking
    def _ensure_dir(self) -> None:
        directory = self.path.parent
        if not directory.exists():
            directory.mkdir(parents=True, mode=0o700, exist_ok=True)
            _fsync_dir(directory.parent)

    @contextlib.contextmanager
    def _locked(self, timeout: float | None = None) -> Iterator[None]:
        wait = self.lock_timeout_s if timeout is None else timeout
        if not self._thread_lock.acquire(timeout=wait):
            raise LockTimeoutError("the reservations file is busy")
        try:
            self._ensure_dir()
            if self._file_lock is None:
                self._file_lock = FileLock(str(self.lock_path), mode=self.mode)
            try:
                self._file_lock.acquire(timeout=wait)
            except Timeout:
                raise LockTimeoutError("the reservations file is busy") from None
            try:
                yield
            finally:
                self._file_lock.release()
        finally:
            self._thread_lock.release()

    # --------------------------------------------------------------- journal
    def _load_journal(self, *, repair: bool) -> list[Intent]:
        """Parse new journal lines (another process may have appended some).

        The parsed state is cached; a replaced journal (rotation by another process:
        new inode) or a shorter one is read again from the start.
        """
        try:
            st = self.journal_path.stat()
        except FileNotFoundError:
            self._reset_cache()
            return self._journal
        identity = (st.st_dev, st.st_ino)
        if identity != self._journal_identity or st.st_size < self._journal_size:
            self._reset_cache()
            self._journal_identity = identity
        size = st.st_size
        if size == self._journal_size:
            return self._journal
        fd = os.open(self.journal_path, os.O_RDONLY | _OPEN_FLAGS)
        try:
            data = os.pread(fd, size - self._journal_size, self._journal_size)
        finally:
            os.close(fd)
        complete, sep, torn = data.rpartition(b"\n")
        try:
            for raw in complete.split(b"\n"):
                if raw.strip():
                    self._add(self._parse_intent(raw))
        except IntegrityError:
            self._reset_cache()  # never keep a half-parsed state
            raise
        self._journal_size += len(complete) + len(sep)
        if torn and repair:
            # A torn intent was never followed by a data write (fsync comes first).
            logger.warning("Dropping a torn journal record (crash while writing it)")
            os.truncate(self.journal_path, self._journal_size)
        return self._journal

    def _add(self, intent: Intent) -> None:
        if intent.carried:
            self._index(intent)
            return
        self._journal.append(intent)
        # every intent but the last is decided by the one after it
        while self._decided < len(self._journal) - 1:
            current, following = self._journal[self._decided], self._journal[self._decided + 1]
            if following.off >= current.end:
                self._index(current)
            self._decided += 1

    def _index(self, intent: Intent) -> None:
        self._ids.add(intent.id)
        if intent.key is None:
            self._legacy[intent.id] = intent
        else:
            self._by_key[(intent.id, intent.key)] = intent

    @staticmethod
    def _parse_intent(raw: bytes) -> Intent:
        try:
            data = json.loads(raw)
            version = data.get("v")
            if version not in {JOURNAL_VERSION, LEGACY_JOURNAL_VERSION}:
                raise ValueError("unknown journal version")
            key = fp = None
            if version == JOURNAL_VERSION and "key" in data:
                key, fp = str(data["key"]), str(data["fp"])
            if data.get("carried"):
                return Intent(int(data["id"]), 0, 0, 0, str(data["sha"]), key, fp, carried=True)
            return Intent(
                int(data["id"]),
                int(data["off"]),
                int(data["len"]),
                int(data["pre"]),
                str(data["sha"]),
                key,
                fp,
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise IntegrityError("the journal is corrupt") from None

    def _append_intent(self, intent: Intent) -> None:
        created = not self.journal_path.exists()
        line = (intent.to_json() + "\n").encode()
        fd = os.open(
            self.journal_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _OPEN_FLAGS, self.mode
        )
        try:
            if created:
                os.fchmod(fd, self.mode)
                st = os.fstat(fd)
                self._journal_identity = (st.st_dev, st.st_ino)
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        if created:
            _fsync_dir(self.path.parent)
        self._add(intent)
        self._journal_size += len(line)

    # ------------------------------------------------------------------ file
    def _size(self) -> int:
        try:
            st = os.lstat(self.path)
        except FileNotFoundError:
            return 0
        if not stat.S_ISREG(st.st_mode):
            raise SinkError("the output path is not a regular file")
        return st.st_size

    def _read(self, offset: int, length: int) -> bytes:
        fd = os.open(self.path, os.O_RDONLY | _OPEN_FLAGS)
        try:
            return os.pread(fd, length, offset)
        finally:
            os.close(fd)

    def _verify_last(self, size: int, *, repair: bool) -> Intent | None:
        """Check (and with ``repair`` fix) the last intent; returns it if committed."""
        if not self._journal:
            return None
        last = self._journal[-1]
        if size >= last.end:
            data = self._read(last.off + last.pre, last.len - last.pre)
            if _sha(data) != last.sha:
                raise IntegrityError("the last line does not match the journal")
            if size > last.end:
                logger.warning("The reservations file has %d foreign bytes", size - last.end)
            return last
        if size < last.off:
            raise IntegrityError(
                "the reservations file was truncated, moved or deleted externally "
                "(see `parking-mcp rotate-output --accept-external-change`)"
            )
        if repair and size > last.off:  # torn write: drop the partial line
            logger.warning("Repairing a torn write of the reservations file")
            os.truncate(self.path, last.off)
        # size == start: the intent was recorded, the write never happened
        return None

    def _find(self, entry: ReservationEntry, last: Intent | None) -> Intent | None:
        """The committed record of this approval (or of its id, for version 1 records)."""
        key = approval_key(entry)
        if last is not None and last.id == entry.reservation_id and last.key in {key, None}:
            return last
        found = self._by_key.get((entry.reservation_id, key))
        return found if found is not None else self._legacy.get(entry.reservation_id)

    def _committed_records(self, last: Intent | None) -> list[Intent]:
        records = [*self._legacy.values(), *self._by_key.values()]
        if last is not None and last not in records:
            records.append(last)
        return records

    def _write(self, data: bytes, *, mid_write_fault: bool) -> None:
        created = not self.path.exists()
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _OPEN_FLAGS, self.mode)
        try:
            if created:
                os.fchmod(fd, self.mode)
            view = memoryview(data)
            if mid_write_fault and self.fault is not None:
                view = view[os.write(fd, view[: len(data) // 2]) :]
                os.fsync(fd)
                self.fault("mid_write")  # a test hook raises here to simulate a crash
            while view:  # one write(2) for a regular file; loop only on a short write
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        if created:
            _fsync_dir(self.path.parent)

    # ---------------------------------------------------------------- public
    def append(self, entry: ReservationEntry) -> Outcome:
        """Write the line of ``entry`` exactly once (idempotent by id + approval time)."""
        line = (format_line(entry) + "\n").encode()
        sha, key, fp = _sha(line), approval_key(entry), fingerprint(entry)
        rid = entry.reservation_id
        with self._locked():
            self._load_journal(repair=True)
            last = self._verify_last(self._size(), repair=True)
            size = self._size()
            existing = self._find(entry, last)
            if existing is not None:
                same = existing.fp == fp if existing.key is not None else existing.sha == sha
                if same:
                    return "duplicate"
                logger.error(
                    "Reservation #%d: this approval is already in the file with other "
                    "content; not written (check the file; see README 'Operations')",
                    rid,
                )
                raise ConflictError("the reservation is already recorded with other content")
            if rid in self._ids or (last is not None and last.id == rid):
                logger.warning(
                    "Reservation #%d is already in the file with another approval time "
                    "(database recreated?); written as a new approval",
                    rid,
                )
            if self.header and size == 0:
                self._write((HEADER + "\n").encode(), mid_write_fault=False)
                size = self._size()
            prefix = b"\n" if size and self._read(size - 1, 1) != b"\n" else b""
            data = prefix + line
            if size + len(data) > self.max_bytes:
                raise StorageFullError("the reservations file reached its size limit")
            self._append_intent(Intent(rid, size, len(data), len(prefix), sha, key, fp))
            if self.fault is not None:
                self.fault("after_intent")
            self._write(data, mid_write_fault=True)
            if self.fault is not None:
                self.fault("after_write")
            return "written"

    def rotate(
        self, *, accept_external_change: bool = False, now: datetime | None = None
    ) -> RotationResult:
        """Archive the file (and its journal) as ``<file>.<UTC time>``; start a new one.

        The committed idempotency keys are carried into the new journal, so a retry of
        an archived approval is still a ``duplicate``. A file that fails the integrity
        check (moved, truncated or deleted by someone else) is only rotated with
        ``accept_external_change=True``: the operator confirms that they looked. Then
        the last intent is carried only if its bytes are still verifiable.
        """
        stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        with self._locked():
            self._load_journal(repair=True)
            try:
                last = self._verify_last(self._size(), repair=True)
            except IntegrityError:
                if not accept_external_change:
                    raise IntegrityError(
                        "the reservations file was changed externally; inspect it, then run "
                        "`parking-mcp rotate-output --accept-external-change`"
                    ) from None
                logger.warning("Rotating a reservations file that was changed externally")
                last = None
            records = self._committed_records(last)
            if not self.path.exists() and not self.journal_path.exists():
                return RotationResult(None, 0, 0)
            archive = self._archive_path(stamp)
            lines = 0
            if self.path.exists():
                lines = len(self._read(0, self._size()).splitlines())
            tmp = self.journal_path.with_name(self.journal_path.name + ".tmp")
            payload = "".join(r.as_carried().to_json() + "\n" for r in records).encode()
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _OPEN_FLAGS, self.mode)
            try:
                os.fchmod(fd, self.mode)
                view = memoryview(payload)
                while view:
                    view = view[os.write(fd, view) :]
                os.fsync(fd)
            finally:
                os.close(fd)
            archived: Path | None = None
            if self.path.exists():
                self.path.rename(archive)
                archived = archive
            if self.journal_path.exists():
                self.journal_path.rename(archive.with_name(archive.name + ".journal"))
            tmp.replace(self.journal_path)
            _fsync_dir(self.path.parent)
            self._reset_cache()
            logger.warning(
                "Reservations file rotated (%d lines archived, %d keys carried over)",
                lines,
                len(records),
            )
            return RotationResult(archived, lines, len(records))

    def _archive_path(self, stamp: str) -> Path:
        candidate = self.path.with_name(f"{self.path.name}.{stamp}")
        counter = 1
        while candidate.exists() or candidate.with_name(candidate.name + ".journal").exists():
            candidate = self.path.with_name(f"{self.path.name}.{stamp}-{counter}")
            counter += 1
        return candidate

    def check(self) -> None:
        """Raise ``SinkError`` if the file cannot be written or fails the integrity check."""
        directory = self.path.parent
        target = directory if directory.exists() else directory.parent
        if not os.access(target, os.W_OK | os.X_OK):
            raise SinkError("the output directory is not writable")
        if self.path.exists() and not os.access(self.path, os.W_OK):
            raise SinkError("the output file is not writable")
        if not directory.exists():
            return
        try:
            with self._locked(timeout=1.0):
                self._load_journal(repair=False)
                self._verify_last(self._size(), repair=False)
        except LockTimeoutError:
            return  # a write is in progress: not a fault

    def lines(self) -> list[str]:
        """All lines of the file (tests, demo, evaluation)."""
        if not self.path.exists():
            return []
        return self.path.read_text(encoding="utf-8").splitlines()

    def close(self) -> None:
        """Nothing is held open between appends; kept for the writer interface."""
