"""Stage 4 load / performance test -> eval/load_report.md (generated, never hand-edited).

    python eval/run_load_test.py                     # default profile (< 60 s here)
    python eval/run_load_test.py --profile smoke     # CI (< 30 s)
    python eval/run_load_test.py --only C2,C3 --stdout

Offline: scripted LLMs, temp SQLite files, the real MCP server (in process and as a
subprocess on loopback). Exit code 1 if an integrity invariant fails.
"""

from __future__ import annotations

import sys

from parking_pipeline.loadtest.runner import main

if __name__ == "__main__":
    sys.exit(main())
