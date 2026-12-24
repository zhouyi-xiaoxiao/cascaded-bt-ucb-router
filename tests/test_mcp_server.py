import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import contextlib
import io
import json
import unittest
from unittest import mock
from cascaded_bt_ucb import ArmConfig, CascadedBTUCBRouter, RouterConfig, __version__
from cascaded_bt_ucb.mcp_server import TOOLS, MCPServer, serve

VERSION = "io.modelcontextprotocol/protocolVersion"
META = {VERSION: "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}


def request(method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def started(version="2025-11-25", router=None):
    server = MCPServer(router)
    server.handle(request("initialize", {"protocolVersion": version, "capabilities": {}, "clientInfo": {}}))
    return server


class HandshakeTests(unittest.TestCase):
    def test_initialize_echoes_a_supported_version(self):
        for version in ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"):
            result = MCPServer().handle(request("initialize", {"protocolVersion": version}))["result"]
            self.assertEqual(result["protocolVersion"], version)
            self.assertEqual(result["capabilities"], {"tools": {}})
            self.assertEqual(result["serverInfo"]["version"], __version__)

    def test_initialize_offers_its_latest_for_an_unknown_version(self):
        result = MCPServer().handle(request("initialize", {"protocolVersion": "2.0"}))["result"]
        self.assertEqual(result["protocolVersion"], "2025-11-25")

    def test_tools_need_initialize_or_meta(self):
        server = MCPServer()
        self.assertEqual(server.handle(request("tools/list"))["error"]["code"], -32602)
        self.assertEqual(server.handle(request("ping"))["result"], {})

    def test_results_have_no_fields_from_the_newer_revision(self):
        self.assertEqual(set(started().handle(request("tools/list"))["result"]), {"tools"})

    def test_batches_only_exist_in_one_revision(self):
        batch = [request("ping"), {"jsonrpc": "2.0", "method": "notifications/x"}, request("ping", request_id=2)]
        self.assertEqual([r["id"] for r in started("2025-03-26").handle(batch)], [1, 2])
        self.assertIsNone(started("2025-03-26").handle(batch[1:2]))
        self.assertEqual(started().handle(batch)["error"]["code"], -32600)


class PerRequestTests(unittest.TestCase):
    def test_discover(self):
        result = MCPServer().handle(request("server/discover", {"_meta": META}))["result"]
        self.assertEqual(result["supportedVersions"], ["2026-07-28"])
        self.assertEqual((result["resultType"], result["cacheScope"]), ("complete", "public"))
        self.assertGreaterEqual(result["ttlMs"], 0)
        self.assertEqual(result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "cascaded-bt-ucb-router")

    def test_tools_work_without_a_handshake(self):
        server = MCPServer()
        self.assertEqual(len(server.handle(request("tools/list", {"_meta": META}))["result"]["tools"]), 4)
        call = {"name": "router_status", "arguments": {}, "_meta": META}
        self.assertEqual(server.handle(request("tools/call", call))["result"]["resultType"], "complete")

    def test_unsupported_version(self):
        for version in ("1900-01-01", "2025-11-25"):
            error = MCPServer().handle(request("tools/list", {"_meta": dict(META, **{VERSION: version})}))["error"]
            self.assertEqual(error["code"], -32022)
            self.assertEqual(error["data"], {"supported": ["2026-07-28"], "requested": version})

    def test_missing_metadata(self):
        for params in ({}, {"_meta": {}}, {"_meta": {VERSION: "2026-07-28"}}):
            self.assertEqual(MCPServer().handle(request("server/discover", params))["error"]["code"], -32602)

    def test_removed_methods(self):
        for method in ("ping", "initialize"):
            self.assertEqual(MCPServer().handle(request(method, {"_meta": META}))["error"]["code"], -32601)


class MessageTests(unittest.TestCase):
    def test_notifications_and_responses_get_no_reply(self):
        for message in ({"method": "notifications/initialized"}, {"method": "nope"}, {"method": "tools/list"},
                        {"id": 4, "result": {}}, {"id": 4, "error": {}}):
            self.assertIsNone(MCPServer().handle(dict(message, jsonrpc="2.0")), message)

    def test_error_codes(self):
        server = started()
        cases = (
            (request("nope"), -32601, 1), ({"id": 1, "method": "ping"}, -32600, 1), ("text", -32600, None),
            (request("ping", request_id=None), -32600, None), (request("ping", request_id=True), -32600, None),
            (request("ping", request_id=1.5), -32600, None), ({"jsonrpc": "2.0", "id": 1}, -32600, 1),
            ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []}, -32602, 1),
            (request("tools/call", {"name": "nope"}), -32602, 1), (request("tools/call", {"name": []}), -32602, 1),
            (request("tools/call", {"name": "router_status", "arguments": []}), -32602, 1),
            (request("tools/list", {"cursor": "x"}), -32602, 1), (request("initialize"), -32602, 1),
        )
        for message, code, request_id in cases:
            with self.subTest(message=message):
                reply = server.handle(message)
                self.assertEqual((reply["error"]["code"], reply["id"]), (code, request_id))

    def test_internal_errors_do_not_leak_or_stop_the_server(self):
        server, log = started(), io.StringIO()
        with mock.patch.object(server.router, "status", side_effect=RuntimeError("private detail")), \
                contextlib.redirect_stderr(log):
            reply = server.handle(request("tools/call", {"name": "router_status"}))
        self.assertEqual(reply["error"], {"code": -32603, "message": "internal error"})
        self.assertNotIn("private detail", log.getvalue())

    def test_stdio_stream(self):
        lines = [json.dumps(request("initialize", {"protocolVersion": "2025-11-25"})),
                 json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}), "", "{broken", "[" * 100000,
                 json.dumps(request("tools/list", request_id="a"))]
        out = io.StringIO()
        serve(io.StringIO("\n".join(lines) + "\n"), out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, None, None, "a"])
        self.assertEqual([replies[i]["error"]["code"] for i in (1, 2)], [-32700, -32700])


class ToolTests(unittest.TestCase):
    def call(self, server, name, **arguments):
        return server.handle(request("tools/call", {"name": name, "arguments": arguments}))["result"]

    def test_every_tool_has_a_closed_object_schema(self):
        self.assertEqual([tool["name"] for tool in TOOLS],
                         ["route_query", "report_outcome", "compact_context", "router_status"])
        for tool in TOOLS:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertIs(tool["inputSchema"]["additionalProperties"], False)

    def test_route_and_feedback(self):
        server = started()
        routed = self.call(server, "route_query", prompt="write code")
        self.assertEqual(json.loads(routed["content"][0]["text"]), routed["structuredContent"])
        decision = routed["structuredContent"]["decision_id"]
        silent = self.call(server, "report_outcome", decision_id=decision, reward=.8)["structuredContent"]
        self.assertEqual(silent, {"updated": False, "reason": "unverified"})
        checked = self.call(server, "report_outcome", decision_id=decision, reward=.8, verified=True)
        self.assertTrue(checked["structuredContent"]["updated"])

    def test_bad_arguments_are_tool_errors_that_do_not_repeat_the_value(self):
        server = started()
        for name, arguments in (
            ("route_query", {}), ("route_query", {"prompt": 5}), ("route_query", {"prompt": "x", "confidential": "marker"}),
            ("route_query", {"prompt": "x", "marker": 1}), ("route_query", {"prompt": "x", "features": ["marker"]}),
            ("report_outcome", {"decision_id": "x", "reward": 2}), ("report_outcome", {"decision_id": "marker", "reward": 1}),
            ("report_outcome", {"decision_id": "x", "reward": float("nan")}), ("report_outcome", {"decision_id": "x", "reward": 10 ** 400}),
            ("router_status", {"marker": 1}),
            ("compact_context", {"messages": ["marker"], "summary": ""}),
        ):
            with self.subTest(name=name, arguments=arguments):
                result = self.call(server, name, **arguments)
                self.assertTrue(result["isError"])
                self.assertNotIn("marker", result["content"][0]["text"])

    def test_confidential_without_a_local_arm_is_an_error(self):
        server = started(router=CascadedBTUCBRouter(RouterConfig([ArmConfig("cloud")])))
        self.assertTrue(self.call(server, "route_query", prompt="x", confidential=True)["isError"])

    def test_compact(self):
        messages = [{"role": "user", "content": "x" * 400} for _ in range(8)]
        result = self.call(started(), "compact_context", messages=messages, context_limit=500,
                           summary="facts from the earlier turns")["structuredContent"]
        self.assertTrue(result["compacted"])


if __name__ == "__main__":
    unittest.main()
