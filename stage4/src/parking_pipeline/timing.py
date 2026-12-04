"""Per-node timings and structured logs of the pipeline graph.

* ``timed_node`` wraps a node function ``(state, config)``; LangGraph still injects the
  run config (the wrapper keeps that signature) and interrupts propagate unchanged
  (``GraphInterrupt`` is not recorded as a timing: the node did not finish).
* ``NodeTimings`` keeps the last samples per node (thread-safe) and counters
  (e.g. ``deferred``); ``/admin/pipeline/health`` shows p50/p95/max.
* Logs carry the reservation id and a *hash* of the thread id only - never names,
  plates, message texts or keys.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp

logger = logging.getLogger("parking_pipeline.graph")
NodeFunction = Callable[[Any, RunnableConfig], Any]
EventListener = Callable[[str, dict[str, Any]], None]
MAX_SAMPLES = 10_000
#: fields a structured log record may carry (allow-list: nothing else is emitted)
LOG_FIELDS = ("event", "node", "ms", "rid", "thread", "status", "decision", "via", "code")


def thread_hash(thread_id: str) -> str:
    """Stable, non-reversible short id of a conversation for logs and traces."""
    return hashlib.sha256(thread_id.encode()).hexdigest()[:8]


def percentile(values: Iterable[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in 0..100): the smallest sample >= q% of all."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def thread_of(config: RunnableConfig | None) -> str:
    return str(((config or {}).get("configurable") or {}).get("thread_id", "anonymous"))


def log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """``event=<name> key=value ...`` with the same fields as JSON ``extra``."""
    clean = {k: v for k, v in fields.items() if k in LOG_FIELDS and v is not None}
    text = " ".join([f"event={event}", *(f"{k}={v}" for k, v in clean.items())])
    logger.log(level, text, extra={"pipeline": {"event": event, **clean}})


class NodeTimings:
    def __init__(self, max_samples: int = MAX_SAMPLES) -> None:
        self._samples: dict[str, deque[float]] = {}
        self._counters: dict[str, int] = {}
        self._max = max_samples
        self._lock = threading.Lock()
        self._listeners: list[EventListener] = []

    def add_listener(self, listener: EventListener) -> None:
        """Called with ``(event, fields)`` for every node run and counter (demo trace)."""
        self._listeners.append(listener)

    def _emit(self, event: str, fields: dict[str, Any]) -> None:
        for listener in list(self._listeners):
            try:
                listener(event, fields)
            except Exception as exc:  # a listener must never break a node
                logger.warning("Timing listener failed: %s", type(exc).__name__)

    def record(self, name: str, seconds: float) -> None:
        with self._lock:
            self._samples.setdefault(name, deque(maxlen=self._max)).append(seconds * 1000)
        self._emit("node", {"node": name, "ms": round(seconds * 1000, 1)})

    def count(self, name: str, **fields: Any) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + 1
        self._emit(name, fields)

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def samples(self, name: str) -> list[float]:
        with self._lock:
            return list(self._samples.get(name, ()))

    def snapshot(self) -> dict[str, dict[str, float | int | None]]:
        with self._lock:
            data = {name: list(values) for name, values in self._samples.items()}
        return {
            name: {
                "count": len(values),
                "p50_ms": _round(percentile(values, 50)),
                "p95_ms": _round(percentile(values, 95)),
                "max_ms": _round(max(values) if values else None),
            }
            for name, values in sorted(data.items())
        }

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._counters.clear()


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def timed_node(name: str, timings: NodeTimings, fn: NodeFunction) -> NodeFunction:
    """``fn`` with timing + an ``event=node`` log line; the signature stays ``(state, config)``."""

    def node(state: Any, config: RunnableConfig) -> Any:
        started = time.perf_counter()
        try:
            result = fn(state, config)
        except GraphBubbleUp:  # interrupt()/Command: control flow, not a finished run
            raise
        _finished(name, timings, started, config)
        return result

    node.__name__ = name
    node.__qualname__ = name
    node.__doc__ = fn.__doc__
    return node


def timed_subgraph(name: str, timings: NodeTimings, graph: Any) -> NodeFunction:
    """A compiled graph as a timed node; ``graph`` stays a direct nonlocal of the node
    function, so LangGraph still finds it as a subgraph (``get_graph(xray=1)``)."""

    def node(state: Any, config: RunnableConfig) -> Any:
        started = time.perf_counter()
        result = graph.invoke(state, config)
        _finished(name, timings, started, config)
        return result

    node.__name__ = name
    node.__qualname__ = name
    return node


def _finished(name: str, timings: NodeTimings, started: float, config: RunnableConfig) -> None:
    elapsed = time.perf_counter() - started
    timings.record(name, elapsed)
    log_event(
        "node",
        level=logging.DEBUG,
        node=name,
        ms=round(elapsed * 1000, 1),
        thread=thread_hash(thread_of(config)),
    )


# ------------------------------------------------------------------- log format
class JsonFormatter(logging.Formatter):
    """One JSON object per line; pipeline records add their allow-listed fields."""

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
        }
        fields = getattr(record, "pipeline", None)
        if isinstance(fields, dict):
            data.update({k: v for k, v in fields.items() if k in LOG_FIELDS})
        else:
            data["message"] = record.getMessage()
        if record.exc_info and record.exc_info[0] is not None:
            data["exc_type"] = record.exc_info[0].__name__  # type only: texts may hold data
        return json.dumps(data, ensure_ascii=False)


def configure_logging(*, json_logs: bool, level: int = logging.WARNING) -> None:
    """Root handler (text or JSON); ``parking_pipeline`` logs at INFO."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if json_logs
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    logging.getLogger("parking_pipeline").setLevel(min(level, logging.INFO))
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)
