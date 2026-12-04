"""Stage 4 scenario evaluation -> eval/report.md (generated, never hand-edited).

    python eval/run_pipeline_eval.py --mode offline [--stdout] [--out PATH]

Offline only: scripted LLMs, the production wiring, the real MCP server app in process.
Exit code 1 if a scenario fails.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from parking_pipeline.evaluation import render_report, run_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["offline"], default="offline")
    parser.add_argument("--stdout", action="store_true", help="print instead of writing")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("report.md"))
    args = parser.parse_args()
    root = logging.getLogger()  # quiet: the report is the output (no lastResort handler)
    root.addHandler(logging.NullHandler())
    root.setLevel(logging.CRITICAL)
    results = run_evaluation()
    report = render_report(results, mode=args.mode)
    if args.stdout:
        print(report)
    else:
        args.out.write_text(report, encoding="utf-8")
        print(f"Report written to {args.out}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
