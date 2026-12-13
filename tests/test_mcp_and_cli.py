import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import io
import json
import subprocess
import os
import sys
import unittest
from cascaded_bt_ucb.benchmark import run_benchmark
from cascaded_bt_ucb.mcp_server import MCPServer, serve


class MCPCLITests(unittest.TestCase):
    def test_initialize(self):
        result = MCPServer().handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(result["result"]["serverInfo"]["version"], "0.1.0")

    def test_tools_list(self):
        result = MCPServer().handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(len(result["result"]["tools"]), 4)

    def test_route_tool_and_feedback(self):
        server = MCPServer()
        value = server.call_tool("route_query", {"prompt": "write code"})
        self.assertIn("decision_id", value)
        feedback = server.call_tool("report_outcome", {"decision_id": value["decision_id"], "reward": .8})
        self.assertTrue(feedback["updated"])

    def test_status_tool(self):
        self.assertEqual(MCPServer().call_tool("router_status", {})["schema_version"], 2)

    def test_stdio_roundtrip(self):
        inp = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n")
        out = io.StringIO(); serve(inp, out)
        self.assertEqual(json.loads(out.getvalue())["id"], 1)

    def test_bad_method(self):
        result = MCPServer().handle({"jsonrpc": "2.0", "id": 3, "method": "nope"})
        self.assertIn("error", result)

    def test_benchmark_determinism(self):
        self.assertEqual(run_benchmark(42, 20), run_benchmark(42, 20))

    def test_cli_help(self):
        result = subprocess.run([sys.executable, "-m", "cascaded_bt_ucb.cli", "--help"], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src")))
        self.assertEqual(result.returncode, 0)
        self.assertIn("bench", result.stdout)

    def test_cli_bench(self):
        result = subprocess.run([sys.executable, "-m", "cascaded_bt_ucb.cli", "bench", "--seed", "42", "--rounds", "5"], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src")))
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["seed"], 42)


if __name__ == "__main__": unittest.main()
