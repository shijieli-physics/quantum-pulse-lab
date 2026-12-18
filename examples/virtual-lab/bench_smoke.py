"""Run the isolated benchmark tools through a real MCP stdio client, with no LLM."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from quantum_pulse_lab.bench import rule_agent


async def smoke(report):
    env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE") if k in os.environ}
    server = StdioServerParameters(command=sys.executable, args=[
        "-m", "quantum_pulse_lab.bench_mcp", "--development", "--stress", "--seeds", "1",
        "--report", str(report)], env=env)
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            assert {t.name for t in (await client.list_tools()).tools} == {"get_observation", "submit_action"}
            attempted_replay = False
            while True:
                reply = await client.call_tool("get_observation", {})
                assert not reply.isError, reply.content
                packet = reply.structuredContent or json.loads(reply.content[0].text)
                if packet["complete"]:
                    assert packet["summary"][0]["episodes"] == 6
                    break
                assert not report.exists()
                data = packet["observation"]
                assert "profile" not in data and "seed" not in data
                params = dict(turn=packet["turn"], action=rule_agent(data))
                response = await client.call_tool("submit_action", params)
                assert not response.isError, response.content
                if not attempted_replay:
                    assert (await client.call_tool("submit_action", params)).isError
                    attempted_replay = True
    with ZipFile(report) as z:
        assert len(z.read("trials.jsonl").splitlines()) == 6
    print("Six blind tasks completed through MCP. Stale turn rejected.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(smoke(Path(folder)/"report.zip"))
