"""Connect with the official Python MCP client, release 1.x or 2.x."""
import sys
from pathlib import Path
SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, SRC)
import asyncio
import importlib.util
import os
import tempfile
import unittest

HAVE_CLIENT = importlib.util.find_spec("mcp") is not None
TOOLS = ["route_query", "report_outcome", "compact_context", "router_status"]


@unittest.skipUnless(HAVE_CLIENT, "the official MCP client is not installed")
class OfficialClientTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        from mcp import StdioServerParameters
        self.parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "cascaded_bt_ucb.cli", "mcp-serve", "--state", os.path.join(folder.name, "state.json")],
            env=dict(os.environ, PYTHONPATH=SRC))

    async def use(self, client):
        self.assertEqual([tool.name for tool in (await client.list_tools()).tools], TOOLS)
        routed = await client.call_tool("route_query", {"prompt": "confidential draft"})
        decision = getattr(routed, "structured_content", None) or routed.structuredContent
        self.assertTrue(decision["arm_id"].startswith("local-"))
        learned = await client.call_tool(
            "report_outcome", {"decision_id": decision["decision_id"], "reward": 1, "verified": True})
        self.assertIn('"updated": true', learned.content[0].text)
        refused = await client.call_tool("report_outcome", {"decision_id": "missing", "reward": 1})
        self.assertIn("unknown or expired", refused.content[0].text)

    def test_handshake_revision(self):
        async def run():
            from mcp import ClientSession
            from mcp.client.stdio import stdio_client
            async with stdio_client(self.parameters) as (read, write), ClientSession(read, write) as session:
                result = await session.initialize()
                version = getattr(result, "protocol_version", None) or result.protocolVersion
                self.assertEqual(version, "2025-11-25")
                await self.use(session)
        asyncio.run(asyncio.wait_for(run(), 60))

    def test_per_request_revision(self):
        try:
            from mcp import Client
        except ImportError:
            self.skipTest("client 1.x only speaks the handshake revisions")

        async def run():
            async with Client(self.parameters) as client:
                self.assertEqual(client.protocol_version, "2026-07-28")
                await self.use(client)
        asyncio.run(asyncio.wait_for(run(), 60))


if __name__ == "__main__":
    unittest.main()
