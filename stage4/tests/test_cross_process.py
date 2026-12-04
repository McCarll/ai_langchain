"""Real processes over real sockets on localhost: ``parking-pipeline serve --offline``
(the orchestrator) + ``parking-mcp serve-mcp`` (the MCP server), driven by httpx.

The orchestrator is killed with SIGKILL right after the administrator's decision,
before the graph was resumed, and restarted on the same database and checkpoint file.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from parking_pipeline.loadtest.harness import McpProcess, free_port
from parking_pipeline.offline import make_customer
from tests.conftest import ADMIN_KEY, CHAT_KEY, MCP_KEY, make_settings

pytestmark = pytest.mark.subprocess


def wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"process exited with {proc.returncode}")
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise AssertionError(f"{url} not healthy in time")


def spawn_serve(env: dict[str, str], log: Path, *extra: str) -> subprocess.Popen:
    with log.open("ab") as handle:
        return subprocess.Popen(
            [sys.executable, "-m", "parking_pipeline.cli", "serve", "--offline", *extra],
            env={**os.environ, "PIPELINE_ENV_FILES": "none", **env},
            stdout=subprocess.DEVNULL,
            stderr=handle,
        )


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(5)


def test_chat_approve_kill_restart_exactly_one_line(tmp_path):
    settings = make_settings(tmp_path)
    mcp_port, port = free_port(), free_port()
    mcp = McpProcess(settings, port=mcp_port, log=tmp_path / "mcp.log")
    env = {
        "ADMIN_API_KEY": ADMIN_KEY,
        "PIPELINE_CHAT_KEY": CHAT_KEY,
        "MCP_API_KEY": MCP_KEY,
        "MCP_SERVER_URL": mcp.url,
        "DATABASE_URL": settings.database_url,
        "CHECKPOINT_DB_PATH": settings.checkpoint_db_path,
        "PIPELINE_API_PORT": str(port),
        "SEED_DEMO_RESERVATIONS": "false",
        "EMBEDDING_PROVIDER": "hashing",
        "GUARDRAILS_BACKEND": "regex",
        "ADMIN_SWEEP_INTERVAL_S": "0.2",
        "PIPELINE_RESUME_INTERVAL_S": "0.2",
        "ADMIN_RETRY_MAX_BACKOFF_S": "1",
    }
    base = f"http://127.0.0.1:{port}"
    log = tmp_path / "serve.log"
    chat = {"X-Chat-Key": CHAT_KEY}
    mcp.start()
    serve = spawn_serve(env, log, "--no-resumer")
    try:
        wait_healthy(f"{base}/health", serve)
        # a second orchestrator on the same checkpoint file is refused
        second = spawn_serve({**env, "PIPELINE_API_PORT": str(free_port())}, log)
        assert second.wait(60) == 2
        customer = make_customer(0, _tomorrow())
        token, reply = _book_over_http(base, chat, customer)
        assert reply["awaiting_admin"]
        rid = reply["reservation_id"]
        decision = httpx.post(
            f"{base}/admin/reservations/{rid}/decision",
            json={"decision": "approve"},
            headers={"X-API-Key": ADMIN_KEY},
            timeout=30,
        )
        assert decision.status_code == 200 and decision.json()["applied"]
    finally:
        serve.kill()  # kill -9 before the graph was resumed
        serve.wait(10)
    restarted = spawn_serve(env, log)
    try:
        wait_healthy(f"{base}/health", restarted)
        deadline = time.monotonic() + 30
        trace: dict = {}
        while time.monotonic() < deadline:
            trace = httpx.get(
                f"{base}/admin/pipeline/trace/{rid}", headers={"X-API-Key": ADMIN_KEY}, timeout=10
            ).json()
            if trace["stage"] == "recorded":
                break
            time.sleep(0.2)
        notices = httpx.get(
            f"{base}/chat/{token}/notices",
            headers=chat,
            timeout=10,  # valid after restart
        ).json()["notices"]
        assert trace["stage"] == "recorded", trace
        assert len(notices) == 1 and "APPROVED" in notices[0]
        lines = settings.output_path.read_text().splitlines()
        assert len(lines) == 1 and lines[0].startswith(f"{customer.name} | {customer.plate} | ")
        health = httpx.get(f"{base}/pipeline/health", timeout=10).json()
        assert health["status"] == "ok", health
    finally:
        stop(restarted)
        mcp.stop()
    stderr = log.read_text(errors="replace")
    for secret in (ADMIN_KEY, CHAT_KEY, MCP_KEY, token, customer.first_name, customer.plate):
        assert secret not in stderr


def _book_over_http(base: str, chat: dict, customer) -> tuple[str, dict]:
    """The booking turns; the server issues the conversation token with the first reply."""
    reply: dict = {}
    token = None
    for text in customer.booking_turns():
        response = httpx.post(
            f"{base}/chat", json={"thread_id": token, "message": text}, headers=chat, timeout=30
        )
        assert response.status_code == 200, response.text
        reply = response.json()
        token = reply["thread_id"]
    assert token is not None
    return token, reply


def _tomorrow():
    from datetime import datetime, timedelta

    from parking_bot.reservation import make_clock

    return datetime.combine(
        make_clock("Europe/Berlin")().date() + timedelta(days=1), datetime.min.time()
    )
