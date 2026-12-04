"""Run the load scenarios and write the report (``eval/run_load_test.py`` is a wrapper).

python eval/run_load_test.py [--profile smoke|default|full] [--only A1,C2] [--out PATH]
                             [--stdout] [--strict] [--seed N]

Exit code 1 if any invariant fails (or, with ``--strict``, a latency gate is missed).
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from parking_pipeline.loadtest import scenarios as sc
from parking_pipeline.loadtest.profiles import PROFILES, Profile
from parking_pipeline.loadtest.report import conditions, render_markdown

#: generous order-of-magnitude gates (warnings unless --strict): series -> p95 ms
P95_GATES_MS = {"ask": 2000.0, "http_chat": 2000.0, "decide": 1000.0, "chat_turn": 3000.0}
THROUGHPUT_GATES = {"mcp_write": 20.0}
NOISY_LOGGERS = ("parking_mcp", "parking_admin", "parking_pipeline", "httpx", "mcp")

Runner = Callable[[Profile, Path, int], sc.ScenarioLoadResult]
RUNNERS: dict[str, Runner] = {
    "A1": lambda p, d, s: sc.scenario_a1(p, d),
    "A2": lambda p, d, s: sc.scenario_a2(p, d),
    "B1": sc.scenario_b1,
    "B2": sc.scenario_b2,
    "B3": lambda p, d, s: sc.scenario_b3(p, d),
    "C1": lambda p, d, s: sc.scenario_c1(p, d),
    "C2": lambda p, d, s: sc.scenario_c2(p, d),
    "C3": lambda p, d, s: sc.scenario_c3(p, d),
    "D1": lambda p, d, s: sc.scenario_d1(p, d),
}


def run_all(
    profile: Profile,
    *,
    only: Sequence[str] = sc.SCENARIO_IDS,
    seed: int = 7,
    directory: Path | None = None,
    progress: TextIO | None = None,
) -> list[sc.ScenarioLoadResult]:
    results = []
    with tempfile.TemporaryDirectory(prefix="parking-load-") as tmp:
        base = directory or Path(tmp)
        for scenario_id in only:
            started = time.perf_counter()
            try:
                result = RUNNERS[scenario_id](profile, base, seed)
            except Exception as exc:  # a crashed scenario is a failed scenario
                result = sc.ScenarioLoadResult(scenario_id, "crashed", {})
                result.invariants = {f"scenario ran ({type(exc).__name__})": False}
                logging.getLogger(__name__).exception("Scenario %s crashed", scenario_id)
            results.append(result)
            if progress is not None:
                print(
                    f"{scenario_id}: {'PASS' if result.passed else 'FAIL'} "
                    f"({time.perf_counter() - started:.1f} s)",
                    file=progress,
                    flush=True,
                )
    return results


def latency_warnings(results: list[sc.ScenarioLoadResult]) -> list[str]:
    warnings = []
    for result in results:
        for name, stats in result.stats.items():
            gate = P95_GATES_MS.get(name)
            if gate is not None and stats.p95_ms is not None and stats.p95_ms > gate:
                warnings.append(f"{result.id} {name}: p95 {stats.p95_ms:.0f} ms > {gate:.0f} ms")
            floor = THROUGHPUT_GATES.get(name)
            if floor is not None and stats.throughput is not None and stats.throughput < floor:
                warnings.append(
                    f"{result.id} {name}: {stats.throughput:.1f} ops/s < {floor:.0f} ops/s"
                )
    return warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 4 load / performance test")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="default")
    parser.add_argument("--only", help="comma list of scenario ids, e.g. A1,C2")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, help="report path (default: eval/load_report.md)")
    parser.add_argument("--stdout", action="store_true", help="print the report instead")
    parser.add_argument("--strict", action="store_true", help="latency gates fail the run")
    return parser


def main(argv: Sequence[str] | None = None, *, out: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = out or sys.stdout
    logging.basicConfig(level=logging.ERROR)
    quiet = {name: logging.getLogger(name).level for name in NOISY_LOGGERS}
    for name in NOISY_LOGGERS:  # expected warnings (outage, 429 probe) are not output
        logging.getLogger(name).setLevel(logging.CRITICAL)
    try:
        return _run(args, out)
    finally:
        for name, level in quiet.items():
            logging.getLogger(name).setLevel(level)


def _run(args: argparse.Namespace, out: TextIO) -> int:
    profile = PROFILES[args.profile]
    only = [s.strip().upper() for s in args.only.split(",")] if args.only else sc.SCENARIO_IDS
    unknown = set(only) - set(RUNNERS)
    if unknown:
        print(f"unknown scenario ids: {sorted(unknown)}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    results = run_all(profile, only=only, seed=args.seed, progress=sys.stderr)
    elapsed = time.perf_counter() - started
    warnings = latency_warnings(results)
    info = conditions(
        profile, seed=args.seed, llm="offline scripted (LoadBrain)", elapsed_s=elapsed
    )
    report = render_markdown(results, info, warnings=warnings)
    if args.stdout:
        print(report, file=out)
    else:
        path = args.out or Path("eval/load_report.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
        print(f"Report written to {path} ({elapsed:.1f} s)", file=out)
    failed = [r.id for r in results if not r.passed]
    if failed:
        print(f"Invariant failures in: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 1 if args.strict and warnings else 0
