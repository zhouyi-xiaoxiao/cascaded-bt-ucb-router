"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from ._version import __version__
from .bandit import CascadedBTUCBRouter, NoAvailableArmError
from .benchmark import format_markdown, run_benchmark, run_sweep
from .compaction import ContextCompactor
from .defaults import default_config
from .mcp_server import serve
from .state import StateError
from .taint import TaintError
from .types import ConfigError, FeedbackEvent, RouteRequest, RouterConfig


def _unit(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _seconds(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError("must be zero or more")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cascaded-router", description="Route prompts to local or cloud arms and learn from verified outcomes")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", help="JSON configuration; a synthetic one is built in")
    shared.add_argument("--state", help="JSON state file, created on first use; overrides state_path in the configuration")

    route = sub.add_parser("route", parents=[shared], help="choose an arm for one prompt")
    route.add_argument("prompt", help="the prompt, or - to read it from standard input")
    route.add_argument("--confidential", action="store_true", help="force a local arm")
    route.add_argument("--preferred-arm")

    feedback = sub.add_parser("feedback", parents=[shared], help="report how a decision turned out")
    feedback.add_argument("decision_id")
    feedback.add_argument("--reward", type=_unit, required=True, help="0 (failure) to 1 (success)")
    feedback.add_argument("--verified", action="store_true",
                          help="the reward was checked by a test, a tool or a person; without this nothing is learned")
    feedback.add_argument("--comparator-arm", help="a second arm that was given the same prompt")
    feedback.add_argument("--comparator-reward", type=_unit)
    feedback.add_argument("--latency", type=_seconds, metavar="SECONDS")

    sub.add_parser("status", parents=[shared], help="show what each arm has learned")
    refill = sub.add_parser("refill", parents=[shared], help="give arms their full quota again")
    refill.add_argument("--arm", help="only this arm")

    compact = sub.add_parser("compact", help="compact a JSON list of messages")
    compact.add_argument("file")
    compact.add_argument("--summary", required=True)
    compact.add_argument("--context-limit", type=_count, default=131072, metavar="TOKENS")

    bench = sub.add_parser("bench", help="run the synthetic regret benchmark")
    bench.add_argument("--seed", type=int, help="first seed (default 0; 1000 with --sweep)")
    bench.add_argument("--seeds", type=_count, help="number of seeds (default 20; 6 with --sweep)")
    bench.add_argument("--rounds", type=_count, default=2000)
    bench.add_argument("--sweep", action="store_true", help="compare settings instead, on separate seeds")
    bench.add_argument("--jobs", type=_count, default=min(4, os.cpu_count() or 1), help="worker processes")
    bench.add_argument("--format", choices=("json", "markdown"), default="json")

    sub.add_parser("mcp-serve", parents=[shared], help="serve the Model Context Protocol over stdio")
    init = sub.add_parser("init-config", help="write an example configuration")
    init.add_argument("path", nargs="?", default="router_config.json")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    return parser


def _router(args: argparse.Namespace) -> CascadedBTUCBRouter:
    config = RouterConfig.from_file(args.config) if args.config else default_config()
    if args.state:
        config.state_path = args.state
    return CascadedBTUCBRouter(config)


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2))


def _run(args: argparse.Namespace) -> None:
    if args.command == "bench":
        chosen = {name: getattr(args, name) for name in ("seed", "seeds") if getattr(args, name) is not None}
        if args.sweep:
            for row in run_sweep(rounds=args.rounds, jobs=args.jobs, **chosen):
                print(json.dumps(row))
            return
        report = run_benchmark(rounds=args.rounds, jobs=args.jobs, **chosen)
        print(format_markdown(report)) if args.format == "markdown" else _print(report)
    elif args.command == "init-config":
        with open(args.path, "w" if args.force else "x", encoding="utf-8") as handle:
            handle.write(json.dumps(default_config().to_dict(), indent=2) + "\n")
        print(args.path)
    elif args.command == "compact":
        messages = json.loads(Path(args.file).read_text(encoding="utf-8"))
        if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
            raise ValueError(f"{args.file} must contain a JSON list of message objects")
        result = ContextCompactor(context_limit=args.context_limit).compact(messages, args.summary)
        _print({"messages": result.messages, "compacted": result.compacted,
                "estimated_tokens": result.estimated_tokens})
    elif args.command == "mcp-serve":
        serve(router=_router(args))
    elif args.command == "route":
        prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
        with _router(args).transaction() as router:
            decision = router.route(RouteRequest(
                prompt, confidential=args.confidential, preferred_arm=args.preferred_arm))
        _print(decision.to_dict())
    elif args.command == "status":
        if args.state and not os.path.exists(args.state):
            raise StateError(f"no state file at {args.state}")
        _print(_router(args).status())
    else:
        router = _router(args)
        if not router.config.state_path:
            raise StateError(f"{args.command} needs --state, or state_path in the configuration")
        with router.transaction():
            if args.command == "refill":
                router.refill(args.arm)
                value = {"refilled": args.arm or "all"}
            else:
                value = router.report_outcome(FeedbackEvent(
                    args.decision_id, args.reward, args.verified, args.comparator_arm,
                    comparator_reward=args.comparator_reward, latency_s=args.latency))
        _print(value)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _run(args)
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 1
    except (ConfigError, StateError, TaintError, NoAvailableArmError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
