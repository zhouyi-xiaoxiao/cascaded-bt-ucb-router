"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import default_config, run_benchmark
from .bandit import CascadedBTUCBRouter
from .compaction import ContextCompactor
from .mcp_server import serve
from .types import RouteRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cascaded-router", description="Local-data-aware cascaded LinUCB router")
    sub = parser.add_subparsers(dest="command", required=True)
    route = sub.add_parser("route", help="route one prompt")
    route.add_argument("prompt")
    route.add_argument("--confidential", action="store_true")
    route.add_argument("--preferred-arm")
    status = sub.add_parser("status", help="show router status")
    status.add_argument("--state")
    compact = sub.add_parser("compact", help="compact JSON messages")
    compact.add_argument("file")
    compact.add_argument("--summary", required=True)
    bench = sub.add_parser("bench", help="run deterministic benchmark")
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--rounds", type=int, default=120)
    sub.add_parser("mcp-serve", help="serve JSON-RPC over stdin/stdout")
    init = sub.add_parser("init-config", help="write example configuration")
    init.add_argument("path", nargs="?", default="router_config.json")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "bench":
        print(json.dumps(run_benchmark(args.seed, args.rounds), indent=2, sort_keys=True)); return 0
    if args.command == "mcp-serve":
        serve(); return 0
    if args.command == "init-config":
        from .benchmark import default_config
        Path(args.path).write_text(json.dumps({"arms": [a.to_dict() for a in default_config().arms]}, indent=2) + "\n", encoding="utf-8"); print(args.path); return 0
    router = CascadedBTUCBRouter(default_config(), seed=42)
    if args.command == "route":
        print(json.dumps(router.route(RouteRequest(args.prompt, confidential=args.confidential, preferred_arm=args.preferred_arm)).to_dict(), indent=2)); return 0
    if args.command == "status":
        if args.state: router.load(args.state)
        print(json.dumps(router.status(), indent=2)); return 0
    if args.command == "compact":
        payload = json.loads(Path(args.file).read_text(encoding="utf-8")); result = ContextCompactor().compact(payload, args.summary); print(json.dumps({"messages": result.messages, "compacted": result.compacted, "estimated_tokens": result.estimated_tokens}, indent=2, ensure_ascii=False)); return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
