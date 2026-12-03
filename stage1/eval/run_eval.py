"""Run the Stage 1 evaluation and write a Markdown report.

    python eval/run_eval.py --mode offline   # no API key: hashing embeddings, no LLM -> report.md
    python eval/run_eval.py --mode openai    # OpenAI embeddings + real LLM -> report_openai.md

The report always states which mode produced it. Inputs (all in ``eval/``):
``dataset.jsonl`` (questions), ``guardrails_heldout.jsonl`` (held-out injection set),
``pii_cases.jsonl`` (output masking) and ``scenarios.jsonl`` (multi-turn bookings).
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from parking_bot.config import get_settings
from parking_bot.evaluation.runner import (
    ExtraSets,
    load_dataset,
    load_guard_cases,
    load_mask_cases,
    load_scenarios,
    render_markdown,
    run_evaluation,
)
from parking_bot.llm import ConfigurationError

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = {"offline": "report.md", "openai": "report_openai.md"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["offline", "openai"], default="offline")
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="default depends on --mode")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N rows")
    parser.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    # Milvus Lite's embedded gRPC server logs a harmless "AllocTimestamp not implemented".
    logging.getLogger("grpc._server").setLevel(logging.CRITICAL)
    items = load_dataset(args.dataset)[: args.limit]
    extra = ExtraSets(
        heldout=load_guard_cases(EVAL_DIR / "guardrails_heldout.jsonl"),
        masking=load_mask_cases(EVAL_DIR / "pii_cases.jsonl"),
        scenarios=load_scenarios(EVAL_DIR / "scenarios.jsonl")[: args.limit],
    )
    settings = get_settings()
    with tempfile.TemporaryDirectory(prefix="parking-eval-") as tmp:
        try:
            report = run_evaluation(settings, items, mode=args.mode, workdir=Path(tmp), extra=extra)
        except ConfigurationError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
    markdown = render_markdown(report)
    if args.stdout:
        print(markdown)
    else:
        output = args.output or EVAL_DIR / DEFAULT_OUTPUT[args.mode]
        output.write_text(markdown, encoding="utf-8")
        print(f"Wrote {output} ({report.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
