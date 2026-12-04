"""Latency statistics of the load test (nearest-rank percentiles, see ``percentile``)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from parking_pipeline.timing import percentile


@dataclass
class LatencyStats:
    """Samples are seconds of *successful* operations; ``errors`` counts failed ones."""

    samples: list[float] = field(default_factory=list)
    errors: int = 0
    elapsed_s: float = 0.0

    @property
    def ok(self) -> int:
        return len(self.samples)

    @property
    def count(self) -> int:
        return self.ok + self.errors

    @property
    def error_rate(self) -> float:
        return self.errors / self.count if self.count else 0.0

    def _ms(self, q: float) -> float | None:
        value = percentile(self.samples, q)
        return None if value is None else value * 1000

    @property
    def p50_ms(self) -> float | None:
        return self._ms(50)

    @property
    def p95_ms(self) -> float | None:
        return self._ms(95)

    @property
    def p99_ms(self) -> float | None:
        return self._ms(99)

    @property
    def mean_ms(self) -> float | None:
        return sum(self.samples) / len(self.samples) * 1000 if self.samples else None

    @property
    def max_ms(self) -> float | None:
        return max(self.samples) * 1000 if self.samples else None

    @property
    def throughput(self) -> float | None:
        """Successful operations per second of the scenario's wall-clock time."""
        return self.ok / self.elapsed_s if self.elapsed_s > 0 else None

    def without_warmup(self, warmup: int) -> LatencyStats:
        """The same stats without the first ``warmup`` samples (start-up effects)."""
        kept = self.samples[warmup:] if len(self.samples) > warmup * 2 else self.samples
        return LatencyStats(list(kept), self.errors, self.elapsed_s)


class Recorder:
    """Thread-safe collection of named latency series."""

    def __init__(self) -> None:
        self._series: dict[str, LatencyStats] = {}
        self._lock = threading.Lock()

    def add(self, name: str, seconds: float | None) -> None:
        """``None`` records an error."""
        with self._lock:
            stats = self._series.setdefault(name, LatencyStats())
            if seconds is None:
                stats.errors += 1
            else:
                stats.samples.append(seconds)

    @contextmanager
    def time(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        except Exception:
            self.add(name, None)
            raise
        self.add(name, time.perf_counter() - started)

    def finish(self, elapsed_s: float, *, warmup: int = 0) -> dict[str, LatencyStats]:
        with self._lock:
            series = dict(self._series)
        result = {}
        for name, stats in series.items():
            stats.elapsed_s = elapsed_s
            result[name] = stats.without_warmup(warmup) if warmup else stats
        return result
