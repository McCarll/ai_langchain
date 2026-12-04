"""Run the Stage 3 (MCP export) scenario evaluation and write a Markdown report.

    python eval/run_mcp_eval.py --mode offline   # scripted LLMs, no key -> eval/report.md
    python eval/run_mcp_eval.py --mode openai    # real LLM (chat/admin) -> report_openai.md

The report always states which mode produced it; never edit its numbers by hand.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from parking_bot.llm import ConfigurationError

from parking_mcp.evaluation import render_markdown, run_evaluation

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = {"offline": "report.md", "openai": "report_openai.md"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["offline", "openai"], default="offline")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    # expected warnings of the outage / unauthorized scenarios would only clutter the run
    logging.getLogger("parking_mcp").setLevel(logging.CRITICAL)
    try:
        report = run_evaluation(offline=args.mode == "offline")
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    markdown = render_markdown(report)
    if args.stdout:
        print(markdown)
    else:
        output = args.output or EVAL_DIR / DEFAULT_OUTPUT[args.mode]
        output.write_text(markdown, encoding="utf-8")
        print(f"{report.passed}/{len(report.results)} scenarios passed -> {output}")
    return 0 if report.passed == len(report.results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
