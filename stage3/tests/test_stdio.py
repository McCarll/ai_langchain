"""``serve-mcp --transport stdio`` (local inspection, e.g. MCP Inspector) speaks MCP."""

import os
import sys

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from parking_mcp.server import TOOL_NAME
from tests.conftest import MCP_KEY
from tests.helpers import entry

pytestmark = pytest.mark.subprocess


def test_stdio_transport_lists_and_calls_the_tool(tmp_path):
    output = tmp_path / "out.txt"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "parking_mcp.cli", "serve-mcp", "--transport", "stdio"],
        env={**os.environ, "MCP_API_KEY": MCP_KEY, "MCP_OUTPUT_FILE": str(output)},
        cwd=str(tmp_path),
    )

    async def main():
        with anyio.fail_after(30):
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                tools = [t.name for t in (await session.list_tools()).tools]
                result = await session.call_tool(TOOL_NAME, entry().tool_arguments())
                return tools, result

    tools, result = anyio.run(main)
    assert tools == [TOOL_NAME]
    assert result.structuredContent["outcome"] == "written"
    assert output.read_text().startswith("John Smith | AB-123-CD")


def test_stdio_transport_still_refuses_a_weak_key(tmp_path):
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-m", "parking_mcp.cli", "serve-mcp", "--transport", "stdio"],
        env={**os.environ, "MCP_API_KEY": "weak", "MCP_OUTPUT_FILE": str(tmp_path / "o.txt")},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2 and "too weak" in proc.stderr
    assert not (tmp_path / "o.txt").exists()
