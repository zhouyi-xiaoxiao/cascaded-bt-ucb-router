"""Minimal JSON-RPC 2.0 stdio server."""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, Optional

from .benchmark import default_config
from .bandit import CascadedBTUCBRouter
from .compaction import ContextCompactor
from .types import FeedbackEvent, RouteRequest


class MCPServer:
    def __init__(self, router: Optional[CascadedBTUCBRouter] = None):
        self.router = router or CascadedBTUCBRouter(default_config())
        self.compactor = ContextCompactor()

    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        request_id = request.get("id")
        try:
            if request.get("jsonrpc") != "2.0":
                raise ValueError("jsonrpc must be 2.0")
            method = request.get("method")
            params = request.get("params") or {}
            if method == "initialize":
                result = {"protocolVersion": "2.0", "serverInfo": {"name": "cascaded-bt-ucb-router", "version": "0.1.0"}}
            elif method == "tools/list":
                result = {"tools": [{"name": n, "description": d} for n, d in (("route_query", "Route a query with taint protection"), ("report_outcome", "Record verified reward"), ("compact_context", "Compact a message list"), ("router_status", "Show router state") )]}
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                result = {"content": [{"type": "text", "text": json.dumps(self.call_tool(name, args), ensure_ascii=False)}]}
            else:
                raise ValueError("unknown method")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32000, "message": str(exc)}}

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "route_query":
            return self.router.route(RouteRequest(prompt=str(args.get("prompt", "")), task_id=args.get("task_id"), confidential=bool(args.get("confidential", False)), features=tuple(args.get("features", ())), preferred_arm=args.get("preferred_arm"))).to_dict()
        if name == "report_outcome":
            return self.router.report_outcome(FeedbackEvent(str(args["decision_id"]), float(args["reward"]), bool(args.get("verified", True)), args.get("comparator_arm"), str(args.get("note", ""))))
        if name == "compact_context":
            result = self.compactor.compact(args.get("messages", []), args.get("summary"))
            return {"messages": result.messages, "estimated_tokens": result.estimated_tokens, "compacted": result.compacted}
        if name == "router_status":
            return self.router.status()
        raise ValueError("unknown tool")


def serve(stdin=None, stdout=None) -> None:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    server = MCPServer()
    for line in stdin:
        if not line.strip():
            continue
        response = server.handle(json.loads(line))
        stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        stdout.flush()
