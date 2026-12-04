"""Child process of the multi-process sink test: appends ids [start, start + count)."""

from __future__ import annotations

import sys

from parking_mcp.sink import ReservationFileSink
from tests.helpers import entry


def main(path: str, start: int, count: int) -> None:
    sink = ReservationFileSink(path)
    for rid in range(start, start + count):
        sink.append(entry(rid, name=f"Proc{start} Driver{rid}", plate=f"MP-{rid:04d}"))
        sink.append(entry(start, name=f"Proc{start} Driver{start}", plate=f"MP-{start:04d}"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
