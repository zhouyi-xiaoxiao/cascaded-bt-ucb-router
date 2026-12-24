"""Model Context Protocol server over stdio, using the standard library only.

Two protocol generations are served. Requests that declare a version in
``_meta`` follow revision 2026-07-28. Clients that open with ``initialize``
get the handshake revisions, 2025-11-25 and earlier.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from ._version import __version__
from .bandit import CascadedBTUCBRouter, NoAvailableArmError
from .compaction import ContextCompactor
from .defaults import default_config
from .state import StateError
from .taint import TaintError
from .types import FeedbackEvent, RouteRequest, is_finite_number

MODERN_VERSIONS = ("2026-07-28",)
HANDSHAKE_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
BATCH_VERSION = "2025-03-26"  # the only revision with JSON-RPC batches

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND = -32700, -32600, -32601
INVALID_PARAMS, INTERNAL_ERROR, UNSUPPORTED_VERSION = -32602, -32603, -32022

META = "io.modelcontextprotocol/"
SERVER_INFO = {"name": "cascaded-bt-ucb-router", "version": __version__}
INSTRUCTIONS = (
    "Call route_query to choose an arm, send the prompt to that arm yourself, then call report_outcome with the "
    "decision_id. Set verified to true only when something other than the model checked the result."
)

_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "route_query",
        "description": "Choose the arm for a prompt. Confidential prompts only ever get a local arm. Nothing is sent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text to scan and route."},
                "confidential": {"type": "boolean", "description": "Force a local arm even if the scan is clean."},
                "features": {"type": "array", "items": {"type": "number"},
                             "description": "Feature vector to use instead of the built-in one."},
                "preferred_arm": {"type": "string", "description": "Use this arm if it is allowed and available."},
            },
            "required": ["prompt"], "additionalProperties": False,
        },
    },
    {
        "name": "report_outcome",
        "description": "Report how a decision turned out. The router learns only from verified outcomes, once each.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decision_id": {"type": "string"},
                "reward": dict(_UNIT, description="0 is a failure, 1 is a full success."),
                "verified": {"type": "boolean", "default": False,
                             "description": "True only if a test, a checker or a person confirmed the reward."},
                "comparator_arm": {"type": "string", "description": "A second arm that was given the same prompt."},
                "comparator_reward": dict(_UNIT, description="The reward of comparator_arm."),
                "latency_s": {"type": "number", "minimum": 0, "description": "Seconds the chosen arm took."},
            },
            "required": ["decision_id", "reward"], "additionalProperties": False,
        },
    },
    {
        "name": "compact_context",
        "description": "Replace the older steps of a long message list with a summary supplied by the caller.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "messages": {"type": "array", "items": {"type": "object"}},
                "summary": {"type": "string"},
                "context_limit": {"type": "integer", "minimum": 1, "description": "Token limit; default 131072."},
            },
            "required": ["messages", "summary"], "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "router_status",
        "description": "Show pulls, estimated weights, quota and breaker state of every arm.",
        "inputSchema": {"type": "object", "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
]
_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in TOOLS}


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code, self.data = code, data


def _check(value: Any, schema: Dict[str, Any], where: str) -> None:
    """Validate the JSON Schema keywords used in TOOLS. Messages never repeat the value."""
    kind = schema["type"]
    number = is_finite_number(value)
    valid = {
        "object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
        "boolean": isinstance(value, bool), "number": number, "integer": number and isinstance(value, int),
    }[kind]
    if not valid:
        raise ValueError(f"{where} must be of type {kind}")
    if "minimum" in schema and value < schema["minimum"]:
        raise ValueError(f"{where} must be at least {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        raise ValueError(f"{where} must be at most {schema['maximum']}")
    if kind == "array":
        for item in value:
            _check(item, schema["items"], f"each item of {where}")
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                raise ValueError(f"{name} is required")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise ValueError(f"{where} may only contain: {', '.join(properties) or 'nothing'}")
        for name, item in value.items():
            if name in properties:
                _check(item, properties[name], name)


def _error(request_id: Any, code: int, message: str, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


class MCPServer:
    def __init__(self, router: Optional[CascadedBTUCBRouter] = None):
        self.router = router or CascadedBTUCBRouter(default_config())
        self.handshake_version: Optional[str] = None

    def handle(self, message: Any) -> Any:
        """Return the reply to one decoded message, or None when none is due."""
        if isinstance(message, list):
            if self.handshake_version != BATCH_VERSION or not message:
                return _error(None, INVALID_REQUEST, "batches are not supported")
            replies = [reply for reply in map(self._handle_one, message) if reply is not None]
            return replies or None
        return self._handle_one(message)

    def _handle_one(self, message: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "a message must be a JSON object")
        request_id, method = message.get("id"), message.get("method")
        id_valid = isinstance(request_id, (str, int)) and not isinstance(request_id, bool)
        if method is None and ("result" in message or "error" in message):
            return None  # a stray response; this server never sends requests
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or ("id" in message and not id_valid):
            return _error(request_id if id_valid else None, INVALID_REQUEST, "invalid JSON-RPC request")
        if "id" not in message:
            return None  # a notification
        try:
            params = message.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            return {"jsonrpc": "2.0", "id": request_id, "result": self._dispatch(method, params)}
        except RpcError as exc:
            return _error(request_id, exc.code, str(exc), exc.data)
        except Exception as exc:  # keep serving; the detail could contain request text
            print(f"internal error: {type(exc).__name__}", file=sys.stderr)
            return _error(request_id, INTERNAL_ERROR, "internal error")

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        meta = params.get("_meta")
        meta = meta if isinstance(meta, dict) else {}
        if META + "protocolVersion" in meta or method == "server/discover":
            return self._modern(method, params, meta)
        if method == "initialize":
            requested = params.get("protocolVersion")
            if not isinstance(requested, str):
                raise RpcError(INVALID_PARAMS, "protocolVersion is required")
            self.handshake_version = requested if requested in HANDSHAKE_VERSIONS else HANDSHAKE_VERSIONS[0]
            return {"protocolVersion": self.handshake_version, "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS}
        if method == "ping":
            return {}
        if method not in ("tools/list", "tools/call"):
            raise RpcError(METHOD_NOT_FOUND, "method not found")
        if self.handshake_version is None:
            raise RpcError(INVALID_PARAMS, f"send initialize first, or declare {META}protocolVersion in _meta")
        return self._tools(method, params)

    def _modern(self, method: str, params: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
        version = meta.get(META + "protocolVersion")
        if not isinstance(version, str):
            raise RpcError(INVALID_PARAMS, f"_meta must contain {META}protocolVersion")
        if version not in MODERN_VERSIONS:
            raise RpcError(UNSUPPORTED_VERSION, "Unsupported protocol version",
                           {"supported": list(MODERN_VERSIONS), "requested": version})
        if not isinstance(meta.get(META + "clientCapabilities"), dict):
            raise RpcError(INVALID_PARAMS, f"_meta must contain {META}clientCapabilities")
        if method == "server/discover":
            result: Dict[str, Any] = {"supportedVersions": list(MODERN_VERSIONS), "capabilities": {"tools": {}},
                                      "instructions": INSTRUCTIONS}
        elif method in ("tools/list", "tools/call"):
            result = self._tools(method, params)
        else:
            raise RpcError(METHOD_NOT_FOUND, "method not found")
        if method != "tools/call":
            result.update(ttlMs=3600000, cacheScope="public")
        result.update(resultType="complete", _meta={META + "serverInfo": SERVER_INFO})
        return result

    def _tools(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "tools/list":
            if params.get("cursor") is not None:
                raise RpcError(INVALID_PARAMS, "unknown cursor")
            return {"tools": TOOLS}
        name, arguments = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in _SCHEMAS:
            raise RpcError(INVALID_PARAMS, "Unknown tool")
        if not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        try:
            value = self.call_tool(name, arguments)
        except (ValueError, KeyError, TaintError, NoAvailableArmError, StateError) as exc:
            return {"content": [{"type": "text", "text": str(exc.args[0])}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(value)}], "structuredContent": value, "isError": False}

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Validate ``args`` against the tool's schema and run it."""
        if name not in _SCHEMAS:
            raise ValueError("unknown tool")
        _check(args, _SCHEMAS[name], "arguments")
        if name == "route_query":
            with self.router.transaction() as router:
                return router.route(RouteRequest(
                    args["prompt"], confidential=args.get("confidential", False),
                    features=tuple(args.get("features", ())), preferred_arm=args.get("preferred_arm"))).to_dict()
        if name == "report_outcome":
            with self.router.transaction() as router:
                return router.report_outcome(FeedbackEvent(
                    args["decision_id"], args["reward"], args.get("verified", False), args.get("comparator_arm"),
                    comparator_reward=args.get("comparator_reward"), latency_s=args.get("latency_s")))
        if name == "compact_context":
            compactor = ContextCompactor(context_limit=args.get("context_limit", 131072))
            result = compactor.compact(args["messages"], args["summary"])
            return {"messages": result.messages, "estimated_tokens": result.estimated_tokens,
                    "compacted": result.compacted}
        self.router.refresh()
        return self.router.status()


def serve(stdin=None, stdout=None, router: Optional[CascadedBTUCBRouter] = None) -> None:
    """Answer one JSON message per input line until end of input."""
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for stream in (stdin, stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    server = MCPServer(router)
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            reply = _error(None, PARSE_ERROR, "invalid JSON")
        else:
            reply = server.handle(message)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
