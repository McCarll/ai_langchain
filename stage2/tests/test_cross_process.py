"""End to end across real processes: chat process -> admin API process -> restarted chat.

1. process A (customer chat) books and exits while its graph waits in ``interrupt()``;
2. process B (``parking-admin serve``: uvicorn + worker) dispatches the request to the
   console notifier and receives the decision over REST;
3. process C (the chat, restarted) resumes the graph from the SQLite checkpoint and
   delivers the decision exactly once.

Only the database file and the checkpoint file connect them.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.conftest import API_KEY

STAGE2_ROOT = Path(__file__).resolve().parents[1]


def _chat(action: str, workdir: Path) -> dict:
    done = subprocess.run(
        [sys.executable, "-m", "tests.chat_process", action, str(workdir)],
        cwd=STAGE2_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for(predicate, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise AssertionError("condition not reached in time")


@pytest.mark.timeout(120)
def test_decision_crosses_processes_and_survives_a_chat_restart(tmp_path):
    booked = _chat("book", tmp_path)
    rid = booked["rid"]
    assert rid is not None and booked["waiting"] is True

    port = _free_port()
    env = {
        **os.environ,
        # explicit values win over any developer .env file
        "DATABASE_URL": f"sqlite:///{tmp_path / 'parking.db'}",
        "ADMIN_API_KEY": API_KEY,
        "ADMIN_API_HOST": "127.0.0.1",
        "ADMIN_NOTIFIER": "console",
        "ADMIN_LLM_ENABLED": "false",
        "ADMIN_SWEEP_INTERVAL_S": "0.2",
        "ADMIN_DECISION_TIMEOUT_S": "900",
        "ADMIN_REMINDER_AFTER_S": "300",
        "ADMIN_AUTO_REJECT_AFTER_S": "0",
        "SEED_DEMO_RESERVATIONS": "false",
    }
    server = subprocess.Popen(
        [sys.executable, "-m", "parking_admin.cli", "serve", "--port", str(port)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    headers = {"X-API-Key": API_KEY}
    try:
        with httpx.Client(base_url=base, headers=headers, timeout=5) as api:
            _wait_for(lambda: api.get("/health").status_code == 200)
            _wait_for(lambda: api.get("/admin/health").json()["sent"] == 1)  # worker sent it
            view = api.get(f"/admin/reservations/{rid}").json()
            assert view["status"] == "pending" and view["notified"] is False
            decided = api.post(
                f"/admin/reservations/{rid}/decision",
                json={"decision": "approve", "decided_by": "e2e"},
            )
            assert decided.status_code == 200 and decided.json()["applied"] is True

            restarted = _chat("notices", tmp_path)
            assert restarted["waiting_before"] is True  # paused graph restored from disk
            (notice,) = restarted["notices"]
            assert "APPROVED" in notice and f"#{rid}" in notice
            assert restarted["again"] == [] and restarted["waiting_after"] is False
            final = api.get(f"/admin/reservations/{rid}").json()
            assert final["notified"] is True and final["decided_by"] == "rest:e2e"
    finally:
        server.terminate()
        output, _ = server.communicate(timeout=15)
    assert f"New parking reservation request #{rid}" in output  # console notifier
    assert API_KEY not in output
