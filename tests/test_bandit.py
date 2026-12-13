import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import tempfile
import unittest
from pathlib import Path
from cascaded_bt_ucb import ArmConfig, CascadedBTUCBRouter, FeedbackEvent, RouteRequest, RouterConfig


class BanditTests(unittest.TestCase):
    def config(self, path=None):
        return RouterConfig([
            ArmConfig("local-fast", local=True, capability_prior=(1,) * 10),
            ArmConfig("cloud-general", capability_prior=(0,) * 10, quota=2),
            ArmConfig("cloud-code", capability_prior=(.2,) * 10, quota=2),
        ], state_path=path, breaker_failure_limit=2, breaker_cooldown_s=999)

    def test_prior_shape(self):
        router = CascadedBTUCBRouter(self.config())
        self.assertEqual(len(router.state["arms"]["local-fast"]["A"]), 10)
        self.assertEqual(router.state["arms"]["local-fast"]["b"][0], 2.0)

    def test_tainted_route_pins_local(self):
        router = CascadedBTUCBRouter(self.config())
        decision = router.route(RouteRequest("private repository secret"))
        self.assertEqual(decision.arm_id, "local-fast")
        self.assertTrue(decision.tainted)

    def test_explicit_confidential_flag_pins_local(self):
        router = CascadedBTUCBRouter(self.config())
        decision = router.route(RouteRequest("ordinary wording", confidential=True))
        self.assertEqual(decision.arm_id, "local-fast")
        self.assertTrue(decision.tainted)

    def test_clean_route_has_decision(self):
        router = CascadedBTUCBRouter(self.config())
        decision = router.route(RouteRequest("write a function"))
        self.assertIn(decision.arm_id, {"local-fast", "cloud-general", "cloud-code"})
        self.assertEqual(len(decision.feature_vector), 10)

    def test_verified_reward_updates(self):
        router = CascadedBTUCBRouter(self.config())
        decision = router.route(RouteRequest("write a function"))
        before = router.state["arms"][decision.arm_id]["pulls"]
        result = router.report_outcome(FeedbackEvent(decision.decision_id, 1.2, verified=True))
        self.assertTrue(result["updated"])
        self.assertEqual(router.state["arms"][decision.arm_id]["pulls"], before + 1)
        self.assertEqual(router.state["arms"][decision.arm_id]["last_reward"], 1.0)

    def test_unverified_reward_does_not_update(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain"))
        result = router.report_outcome(FeedbackEvent(d.decision_id, 0.0, verified=False))
        self.assertFalse(result["updated"])
        self.assertEqual(router.state["arms"][d.arm_id]["pulls"], 0)

    def test_unknown_feedback(self):
        router = CascadedBTUCBRouter(self.config())
        with self.assertRaises(KeyError): router.report_outcome(FeedbackEvent("missing", .5))

    def test_comparator_updates_bt_skill(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain"))
        router.report_outcome(FeedbackEvent(d.decision_id, .9, comparator_arm="cloud-general"))
        self.assertTrue(router.state["comparisons"])

    def test_quota_decreases(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain", preferred_arm="cloud-general"))
        router.report_outcome(FeedbackEvent(d.decision_id, .8))
        self.assertEqual(router.state["arms"]["cloud-general"]["quota_remaining"], 1.0)

    def test_breaker_after_failures(self):
        router = CascadedBTUCBRouter(self.config())
        for _ in range(2):
            d = router.route(RouteRequest("plain", preferred_arm="cloud-general"))
            router.report_outcome(FeedbackEvent(d.decision_id, 0.0))
        self.assertGreater(router.state["arms"]["cloud-general"]["breaker_until"], 0)

    def test_atomic_save_load(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "state.json")
            router = CascadedBTUCBRouter(self.config(path))
            d = router.route(RouteRequest("plain")); router.report_outcome(FeedbackEvent(d.decision_id, .8)); router.save()
            loaded = CascadedBTUCBRouter(self.config(path))
            self.assertEqual(loaded.state["schema_version"], 2)
            self.assertEqual(loaded.state["arms"][d.arm_id]["pulls"], 1)

    def test_schema_migration(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "old.json"
            path.write_text(json.dumps({"schema_version": 1, "arms": {"local-fast": {"pulls": 4}}}))
            router = CascadedBTUCBRouter(self.config(str(path)))
            self.assertEqual(router.state["schema_version"], 2)
            self.assertEqual(router.state["arms"]["local-fast"]["pulls"], 4)

    def test_preferred_enabled_arm(self):
        router = CascadedBTUCBRouter(self.config())
        self.assertEqual(router.route(RouteRequest("plain", preferred_arm="cloud-code")).reason, "preferred")

    def test_disabled_arm_not_selected(self):
        cfg = self.config(); cfg.arms[2] = ArmConfig("cloud-code", enabled=False)
        router = CascadedBTUCBRouter(cfg)
        self.assertNotEqual(router.route(RouteRequest("plain", preferred_arm="cloud-code")).arm_id, "cloud-code")


if __name__ == "__main__": unittest.main()
