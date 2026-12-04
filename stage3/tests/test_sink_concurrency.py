"""No lost, duplicated, torn or interleaved lines under threads and processes."""

import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

import pytest

from parking_mcp.formatting import FIELD_COUNT, parse_line
from parking_mcp.sink import ReservationFileSink
from tests.helpers import entry

STAGE3 = Path(__file__).resolve().parents[1]


def _assert_clean(lines: list[str], expected: int) -> None:
    assert len(lines) == expected
    plates = [parse_line(line)[1] for line in lines]
    assert all(len(parse_line(line)) == FIELD_COUNT for line in lines)
    assert Counter(plates).most_common(1)[0][1] == 1  # no id twice


def test_threads_write_every_id_exactly_once(tmp_path):
    sink = ReservationFileSink(tmp_path / "out.txt")
    outcomes: Counter[str] = Counter()
    lock = threading.Lock()
    errors: list[BaseException] = []

    def work(worker: int) -> None:
        try:
            for i in range(25):
                rid = (worker + 1) * 100 + i
                result = sink.append(entry(rid, name=f"Driver {rid}", plate=f"TH-{rid:04d}"))
                with lock:
                    outcomes[result] += 1
            for i in range(5):  # re-deliveries of ids another thread may be writing
                rid = ((worker + 1) % 16 + 1) * 100 + i
                result = sink.append(entry(rid, name=f"Driver {rid}", plate=f"TH-{rid:04d}"))
                with lock:
                    outcomes[result] += 1
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(w,)) for w in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    _assert_clean(sink.lines(), 400)
    assert outcomes == {"written": 400, "duplicate": 80}


def test_threads_with_separate_sink_objects(tmp_path):
    """Like two servers on one volume: separate instances, only the OS lock in common."""
    path = tmp_path / "out.txt"

    def work(worker: int) -> None:
        sink = ReservationFileSink(path)
        for i in range(20):
            rid = (worker + 1) * 100 + i
            sink.append(entry(rid, name=f"Driver {rid}", plate=f"SO-{rid:04d}"))

    threads = [threading.Thread(target=work, args=(w,)) for w in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    _assert_clean(ReservationFileSink(path).lines(), 80)


@pytest.mark.subprocess
def test_processes_share_one_file(tmp_path):
    path = tmp_path / "out.txt"
    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "tests.sink_worker", str(path), str(start), "50"],
            cwd=STAGE3,
        )
        for start in (1000, 2000, 3000, 4000)
    ]
    assert [p.wait(timeout=60) for p in procs] == [0, 0, 0, 0]
    _assert_clean(ReservationFileSink(path).lines(), 200)
