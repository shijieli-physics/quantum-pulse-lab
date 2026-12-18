"""Launch the virtual tool server and exercise all nine tools over stdio."""
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def smoke():
    env = {k: os.environ[k] for k in ("PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE") if k in os.environ}
    parameters = StdioServerParameters(command=sys.executable,
                                      args=["-m", "quantum_pulse_lab.mcp_server"], env=env)
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert len(names) == 9, names

            async def call(name, **arguments):
                names.discard(name)
                reply = await session.call_tool(name, arguments)
                if reply.isError:
                    raise AssertionError(reply.content)
                return reply.structuredContent or json.loads(reply.content[0].text)

            await call("design_pulse", width_us=12., budget=5)
            assert (await call("get_current_sequence"))["shots"] == 0
            assert (await call("simulate_sequence"))["target_population"] > .999
            row = await call("run_virtual_experiment")
            assert row["shots"] == 1
            assert len((await call("get_oscilloscope_trace", count=48))["drive_v"]) == 48
            feedback = await call("analyze_waveform_error")
            args = dict(expected_shot=1, gain=.7, smoothing_us=.1,
                        advance_us=.75*feedback["latest"]["centroid_lag_us"])
            assert (await call("optimize_waveform", **args))["shots"] == 2
            assert (await session.call_tool("optimize_waveform", args)).isError
            await call("run_virtual_experiment", shots=10)
            result = await call("compare_iterations")
            report = await call("generate_report")
            assert result["shots"] == len(report["history"]) == 5
            assert result["best"]["power_rmse_fs"] < result["baseline"]["power_rmse_fs"]
            assert not names
            print("Nine virtual tools passed. Final shot count:", result["shots"])


if __name__ == "__main__":
    asyncio.run(smoke())
