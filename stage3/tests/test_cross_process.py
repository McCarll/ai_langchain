"""Real processes over real sockets on localhost: ``serve-mcp`` and ``serve-admin``."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from parking_mcp.models import ErrorCode
from parking_mcp.writers import McpReservationWriter, WriteError
from tests.conftest import ADMIN_KEY, MCP_KEY, make_settings
from tests.helpers import EXAMPLE_LINE, entry, reserve

pytestmark = pytest.mark.subprocess


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 30.0) -> None:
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


_LOGS: dict[int, Path] = {}


def spawn(command: list[str], env: dict[str, str], cwd: Path) -> subprocess.Popen:
    """Start ``parking-mcp <command>``; stderr goes to a file (a pipe that nobody drains
    could fill up and block the server). ``MCP_ENV_FILES=none``: the developer's
    ``stage1/2/3/.env`` files are not read (hermetic; e.g. no real Telegram token)."""
    log = cwd / f"{command[0]}-{len(_LOGS)}.log"
    with log.open("wb") as handle:
        proc = subprocess.Popen(
            [sys.executable, "-m", "parking_mcp.cli", *command],
            env={**os.environ, "MCP_ENV_FILES": "none", **env},
            cwd=cwd,
            stdout=subprocess.DEVNULL,
            stderr=handle,
        )
    _LOGS[proc.pid] = log
    return proc


def stderr_of(proc: subprocess.Popen) -> str:
    return _LOGS.pop(proc.pid).read_text(errors="replace")


def stop(proc: subprocess.Popen) -> str:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(5)
    return stderr_of(proc)


@pytest.fixture
def mcp_env(tmp_path):
    port = free_port()
    env = {
        "MCP_API_KEY": MCP_KEY,
        "MCP_PORT": str(port),
        "MCP_OUTPUT_FILE": str(tmp_path / "exports" / "confirmed_reservations.txt"),
        "ADMIN_API_KEY": ADMIN_KEY,
    }
    return env, port


def test_server_over_tcp_auth_and_crash_restart(tmp_path, mcp_env):
    env, port = mcp_env
    url = f"http://127.0.0.1:{port}/mcp"
    output = Path(env["MCP_OUTPUT_FILE"])
    proc = spawn(["serve-mcp"], env, tmp_path)
    try:
        wait_healthy(f"http://127.0.0.1:{port}/health", proc)
        assert httpx.post(url, json={}).status_code == 401  # no token
        with pytest.raises(WriteError) as info:
            McpReservationWriter(url, "wrong-" + "k" * 40, timeout_s=5).write(entry())
        assert info.value.code == ErrorCode.UNAUTHORIZED
        assert not output.exists()
        writer = McpReservationWriter(url, MCP_KEY, timeout_s=5)
        assert writer.check() is True
        assert writer.write(entry()).outcome == "written"
        assert output.read_text() == EXAMPLE_LINE + "\n"
    finally:
        proc.kill()  # kill -9 right after the write: no clean shutdown
        proc.wait(5)
        stderr = stderr_of(proc)
    assert MCP_KEY not in stderr and "John" not in stderr  # nothing sensitive logged

    restarted = spawn(["serve-mcp"], env, tmp_path)
    try:
        wait_healthy(f"http://127.0.0.1:{port}/health", restarted)
        assert McpReservationWriter(url, MCP_KEY).write(entry()).outcome == "duplicate"
        assert output.read_text().splitlines() == [EXAMPLE_LINE]
    finally:
        stop(restarted)


def test_full_path_rest_approval_reaches_the_file(tmp_path, mcp_env):
    """``serve-admin`` (stage 2 API + exporter) -> TCP -> ``serve-mcp`` -> file."""
    env, mcp_port = mcp_env
    admin_port = free_port()
    database = tmp_path / "parking.db"
    settings = make_settings(tmp_path, database_url=f"sqlite:///{database}")
    from parking_bot.chatbot import create_repository

    repository = create_repository(settings)
    try:
        rid = reserve(repository).id
    finally:
        repository.close()
    admin_env = {
        **env,
        "DATABASE_URL": f"sqlite:///{database}",
        "MCP_SERVER_URL": f"http://127.0.0.1:{mcp_port}/mcp",
        "ADMIN_API_PORT": str(admin_port),
        "ADMIN_SWEEP_INTERVAL_S": "0.2",
        "ADMIN_LLM_ENABLED": "false",
        "SEED_DEMO_RESERVATIONS": "false",
        "EMBEDDING_PROVIDER": "hashing",
    }
    mcp = spawn(["serve-mcp"], env, tmp_path)
    admin = spawn(["serve-admin"], admin_env, tmp_path)
    try:
        wait_healthy(f"http://127.0.0.1:{mcp_port}/health", mcp)
        wait_healthy(f"http://127.0.0.1:{admin_port}/health", admin)
        response = httpx.post(
            f"http://127.0.0.1:{admin_port}/admin/reservations/{rid}/decision",
            json={"decision": "approve"},
            headers={"X-API-Key": ADMIN_KEY},
            timeout=10,
        )
        assert response.status_code == 200, response.text
        output = Path(env["MCP_OUTPUT_FILE"])
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not output.exists():
            time.sleep(0.2)
        assert output.read_text().startswith("John Smith | AB-123-CD | 2030-01-08 09:00")
        exports = httpx.get(
            f"http://127.0.0.1:{admin_port}/admin/exports",
            headers={"X-API-Key": ADMIN_KEY},
            timeout=10,
        ).json()
        deadline = time.monotonic() + 10
        while exports[0]["status"] != "written" and time.monotonic() < deadline:
            time.sleep(0.2)
            exports = httpx.get(
                f"http://127.0.0.1:{admin_port}/admin/exports",
                headers={"X-API-Key": ADMIN_KEY},
                timeout=10,
            ).json()
        assert exports[0]["status"] == "written" and exports[0]["writer"] == "mcp"
    finally:
        admin_err = stop(admin)
        stop(mcp)
    assert MCP_KEY not in admin_err and ADMIN_KEY not in admin_err
