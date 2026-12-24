"""Confidential requests never get a cloud arm, and their text is never stored."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import contextlib
import io
import json
import os
import random
import tempfile
import time
import unittest
from cascaded_bt_ucb import (
    ArmConfig, CascadedBTUCBRouter, FeedbackEvent, RouteRequest, RouterConfig, TaintError, TaintPolicy, TaintScanner,
)
from cascaded_bt_ucb.cli import main
from cascaded_bt_ucb.mcp_server import MCPServer

MARKER = "zebra-quartz"
SENSITIVE = (
    "password: " + MARKER, "confidential " + MARKER, MARKER + " person@example.org", "read /home/alice/" + MARKER,
    "Bearer abcdefghijklmnop" + MARKER, "call +00 000 000 0000 " + MARKER, "-----BEGIN " + "PRIVATE KEY----- " + MARKER,
)


def random_router(rng, path=None):
    arms = [ArmConfig(f"arm-{i}", local=rng.random() < .4, enabled=rng.random() < .8,
                      capability_prior=tuple(rng.uniform(-1, 1) for _ in range(rng.randrange(11))),
                      quota=rng.choice([None, 0, 1, 5])) for i in range(rng.randint(1, 5))]
    config = RouterConfig(arms, state_path=path, exploration=rng.choice([0, .2, 5]), breaker_failure_limit=1)
    router = CascadedBTUCBRouter(config)
    for arm in arms:
        if rng.random() < .3:
            router.state["arms"][arm.arm_id]["breaker_until"] = time.time() + 999
    return router


class ConfidentialPropertyTests(unittest.TestCase):
    def test_never_a_cloud_arm(self):
        rng, routed, refused = random.Random(7), 0, 0
        for _ in range(400):
            router = random_router(rng)
            local = {arm.arm_id for arm in router.config.arms if arm.local and arm.enabled}
            for _ in range(4):
                flagged = rng.random() < .5
                request = RouteRequest(
                    "plain text" if flagged else rng.choice(SENSITIVE), confidential=flagged,
                    preferred_arm=rng.choice([None] + [arm.arm_id for arm in router.config.arms]),
                    features=rng.choice([(), tuple(rng.uniform(-5, 5) for _ in range(10))]))
                try:
                    decision = router.route(request)
                except TaintError:
                    refused += 1
                    continue
                routed += 1
                self.assertTrue(decision.tainted)
                self.assertIn(decision.arm_id, local)
                router.report_outcome(FeedbackEvent(decision.decision_id, rng.random()))
        self.assertGreater(min(routed, refused), 100)

    def test_fail_open_policy_does_not_reach_the_router(self):
        scanner = TaintScanner(TaintPolicy(["cloud"], fail_closed=False))
        router = CascadedBTUCBRouter(RouterConfig([ArmConfig("cloud")]), scanner=scanner)
        with self.assertRaises(TaintError):
            router.route(RouteRequest("plain", confidential=True))

    def test_prompt_text_is_never_written_or_returned(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "state.json")
            router = CascadedBTUCBRouter(RouterConfig([ArmConfig("local", local=True)], state_path=path))
            server, replies = MCPServer(router), []
            for prompt in SENSITIVE:
                value = server.call_tool("route_query", {"prompt": prompt})
                replies.append(json.dumps(value))
                server.call_tool("report_outcome", {"decision_id": value["decision_id"], "reward": 1, "verified": True})
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(main(["route", "--state", path, SENSITIVE[0]]), 0)
            for text in replies + [out.getvalue(), Path(path).read_text()]:
                self.assertNotIn(MARKER, text)


if __name__ == "__main__":
    unittest.main()
