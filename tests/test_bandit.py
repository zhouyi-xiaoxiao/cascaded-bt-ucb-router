import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import math
import random
import unittest
from unittest import mock
from cascaded_bt_ucb import (
    ArmConfig, CascadedBTUCBRouter, ConfigError, FeedbackEvent, NoAvailableArmError, RouteRequest, RouterConfig, TaintError,
)


class BanditTests(unittest.TestCase):
    def config(self, path=None, **settings):
        settings.setdefault("breaker_failure_limit", 2)
        return RouterConfig([
            ArmConfig("local-fast", local=True, capability_prior=(1,) * 10),
            ArmConfig("cloud-general", capability_prior=(0,) * 10, quota=2),
            ArmConfig("cloud-code", capability_prior=(.2,) * 10, quota=2),
        ], state_path=path, breaker_cooldown_s=999, **settings)

    def single(self, **settings):
        return CascadedBTUCBRouter(RouterConfig([ArmConfig("only", capability_prior=(.5,) * 10)], **settings))

    def cycle(self, router, reward=.8, arm=None, **event):
        decision = router.route(RouteRequest("plain", preferred_arm=arm))
        return decision, router.report_outcome(FeedbackEvent(decision.decision_id, reward, **event))

    def test_prior_shape(self):
        router = CascadedBTUCBRouter(self.config())
        self.assertEqual(len(router.state["arms"]["local-fast"]["A"]), 10)
        self.assertEqual(router.state["arms"]["local-fast"]["b"][0], 2.0)

    def test_arm_without_prior_starts_neutral(self):
        router = CascadedBTUCBRouter(RouterConfig([ArmConfig("a"), ArmConfig("b", capability_prior=(0, 0))]))
        self.assertEqual(router.state["arms"]["a"]["theta0"], [.5] + [0.0] * 9)
        self.assertEqual(router.state["arms"]["b"]["theta0"], [0.0] * 10)

    # -- learning --------------------------------------------------------

    def test_prior_survives_many_discounted_updates(self):
        router = self.single(discount=.97)
        for _ in range(500):
            d = router.route(RouteRequest("x", features=(1.0,) + (0.0,) * 9))
            router.report_outcome(FeedbackEvent(d.decision_id, .8))
        item = router.state["arms"]["only"]
        # Features 1..9 were never seen, so they must still hold exactly the prior.
        self.assertAlmostEqual(item["A"][5][5], 2.0, places=9)
        self.assertAlmostEqual(item["b"][5], 1.0, places=9)
        self.assertAlmostEqual(router.status()["arms"]["only"]["theta"][5], .5, places=6)

    def test_update_equals_prior_plus_discounted_evidence(self):
        rng, gamma, strength = random.Random(1), .9, 3.0
        router = self.single(discount=gamma, prior_strength=strength)
        history = []
        for _ in range(40):
            x = tuple(rng.random() for _ in range(10))
            reward = rng.random()
            d = router.route(RouteRequest("x", features=x))
            router.report_outcome(FeedbackEvent(d.decision_id, reward))
            history.append((x, reward))
        item, last = router.state["arms"]["only"], len(history) - 1
        for i in range(10):
            b = strength * .5 + sum(gamma ** (last - t) * r * x[i] for t, (x, r) in enumerate(history))
            self.assertAlmostEqual(item["b"][i], b, places=9)
            for j in range(10):
                a = (strength if i == j else 0) + sum(gamma ** (last - t) * x[i] * x[j] for t, (x, _) in enumerate(history))
                self.assertAlmostEqual(item["A"][i][j], a, places=9)

    def test_verified_reward_updates(self):
        router = CascadedBTUCBRouter(self.config())
        decision, result = self.cycle(router, 1.2)
        self.assertTrue(result["updated"])
        self.assertEqual(router.state["arms"][decision.arm_id]["pulls"], 1)
        self.assertEqual(router.state["arms"][decision.arm_id]["last_reward"], 1.0)

    def test_unverified_reward_does_not_update_and_can_be_verified_later(self):
        router = CascadedBTUCBRouter(self.config())
        d, result = self.cycle(router, 0.0, verified=False)
        self.assertFalse(result["updated"])
        self.assertEqual(router.state["arms"][d.arm_id]["pulls"], 0)
        self.assertTrue(router.report_outcome(FeedbackEvent(d.decision_id, .9))["updated"])

    def test_a_decision_is_learned_from_once(self):
        router = CascadedBTUCBRouter(self.config())
        d, _ = self.cycle(router)
        before = router.state["arms"][d.arm_id]["A"]
        again = router.report_outcome(FeedbackEvent(d.decision_id, .1))
        self.assertEqual(again, {"updated": False, "reason": "already reported"})
        self.assertEqual(router.state["arms"][d.arm_id]["pulls"], 1)
        self.assertIs(router.state["arms"][d.arm_id]["A"], before)

    def test_unknown_feedback(self):
        router = CascadedBTUCBRouter(self.config())
        with self.assertRaises(KeyError):
            router.report_outcome(FeedbackEvent("missing", .5))

    def test_non_finite_numbers_are_rejected(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain"))
        for event in (FeedbackEvent(d.decision_id, math.nan), FeedbackEvent(d.decision_id, .5, latency_s=math.inf),
                      FeedbackEvent(d.decision_id, .5, latency_s=-1)):
            with self.assertRaises(ValueError):
                router.report_outcome(event)
        for value in (math.nan, 1e7, 10 ** 400, "1", True):
            with self.assertRaises(ValueError):
                router.route(RouteRequest("plain", features=(value,)))
        self.assertEqual(router.state["arms"][d.arm_id]["pulls"], 0)

    def test_too_many_features_are_rejected(self):
        with self.assertRaises(ValueError):
            self.single().route(RouteRequest("plain", features=(1.0,) * 11))

    def test_memory_is_bounded(self):
        router = CascadedBTUCBRouter(self.config(max_decisions=5))
        first = router.route(RouteRequest("plain", preferred_arm="local-fast"))
        for _ in range(30):
            self.cycle(router, arm="local-fast", comparator_arm="cloud-general", comparator_reward=.1)
        self.assertEqual(len(router.state["decisions"]), 5)
        self.assertEqual(router.state["bt_wins"].keys(), {"local-fast"})
        with self.assertRaises(KeyError):
            router.report_outcome(FeedbackEvent(first.decision_id, .5))

    # -- availability ----------------------------------------------------

    def test_quota_is_spent_when_routing(self):
        router = CascadedBTUCBRouter(self.config())
        router.route(RouteRequest("plain", preferred_arm="cloud-general"))
        self.assertEqual(router.status()["arms"]["cloud-general"]["quota_remaining"], 1.0)

    def test_exhausted_quota_is_never_used_again(self):
        router = CascadedBTUCBRouter(RouterConfig([ArmConfig("cloud", quota=2)]))
        for _ in range(2):
            self.cycle(router)
        with self.assertRaises(NoAvailableArmError):
            router.route(RouteRequest("plain"))
        router.refill("cloud")
        self.assertEqual(router.route(RouteRequest("plain")).arm_id, "cloud")

    def test_low_quota_lowers_the_score(self):
        router = CascadedBTUCBRouter(RouterConfig([ArmConfig("cloud", quota=100)]))
        arm, x = router.config.arms[0], [1.0] + [0.0] * 9
        full = router._score(arm, x)
        router.state["arms"]["cloud"]["quota_used"] = 75.0
        self.assertAlmostEqual(router._score(arm, x), full)
        router.state["arms"]["cloud"]["quota_used"] = 90.0
        self.assertAlmostEqual(router._score(arm, x), full - .35 * .6)

    def test_breaker_opens_after_consecutive_low_rewards_and_closes(self):
        router = CascadedBTUCBRouter(self.config())
        for reward in (0.0, .9, 0.0):
            self.cycle(router, reward, "local-fast")
        self.assertEqual(router.state["arms"]["local-fast"]["breaker_until"], 0.0)
        self.cycle(router, 0.0, "local-fast")
        until = router.state["arms"]["local-fast"]["breaker_until"]
        self.assertGreater(until, 0)
        d = router.route(RouteRequest("plain", preferred_arm="local-fast"))
        self.assertNotEqual(d.arm_id, "local-fast")
        self.assertTrue(d.fallback)
        with mock.patch("cascaded_bt_ucb.bandit.time.time", return_value=until + 1):
            self.assertEqual(router.route(RouteRequest("plain", preferred_arm="local-fast")).arm_id, "local-fast")

    def test_open_breaker_is_not_bypassed(self):
        router = CascadedBTUCBRouter(RouterConfig([ArmConfig("a")], breaker_failure_limit=1, breaker_cooldown_s=999))
        self.cycle(router, 0.0)
        with self.assertRaises(NoAvailableArmError):
            router.route(RouteRequest("plain"))

    def test_latency_is_learned_and_lowers_the_score(self):
        router = self.single()
        arm, x = router.config.arms[0], [0.0] * 10
        self.assertIsNone(router.status()["arms"]["only"]["latency_ewma"])
        self.assertEqual(router._score(arm, x), 0.0)
        self.cycle(router, latency_s=10.0)
        self.assertEqual(router.status()["arms"]["only"]["latency_ewma"], 10.0)
        self.assertAlmostEqual(router._score(arm, x), -.1)
        self.cycle(router, latency_s=20.0)
        self.assertAlmostEqual(router.status()["arms"]["only"]["latency_ewma"], 12.0)

    def test_preferred_enabled_arm(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain", preferred_arm="cloud-code"))
        self.assertEqual((d.arm_id, d.reason, d.fallback), ("cloud-code", "preferred", False))

    def test_disabled_arm_not_selected(self):
        cfg = self.config()
        cfg.arms[2] = ArmConfig("cloud-code", enabled=False)
        d = CascadedBTUCBRouter(cfg).route(RouteRequest("plain", preferred_arm="cloud-code"))
        self.assertNotEqual(d.arm_id, "cloud-code")
        self.assertTrue(d.fallback)

    # -- paired comparisons ----------------------------------------------

    def test_comparison_moves_skills_and_choice(self):
        arms = [ArmConfig("a"), ArmConfig("b")]
        router = CascadedBTUCBRouter(RouterConfig(arms, bt_weight=.5, prior_strength=1e6))
        self.assertEqual(router.route(RouteRequest("plain")).arm_id, "a")
        for _ in range(5):
            self.cycle(router, .4, "a", comparator_arm="b", comparator_reward=.6)
        skills = {name: arm["bt_skill"] for name, arm in router.status()["arms"].items()}
        self.assertLess(skills["a"], 0)
        self.assertAlmostEqual(skills["a"] + skills["b"], 0, places=9)
        self.assertEqual(router.route(RouteRequest("plain")).arm_id, "b")

    def test_tie_counts_half_for_each(self):
        router = CascadedBTUCBRouter(self.config())
        self.cycle(router, .5, "local-fast", comparator_arm="cloud-code", comparator_reward=.5)
        self.assertEqual(router.state["bt_wins"], {"local-fast": {"cloud-code": .5}, "cloud-code": {"local-fast": .5}})
        self.assertEqual(router.state["arms"]["cloud-code"]["bt_skill"], 0.0)

    def test_incomplete_or_invalid_comparison_changes_nothing(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain", preferred_arm="cloud-code"))
        for event in (dict(comparator_arm="local-fast"), dict(comparator_reward=.5),
                      dict(comparator_arm="cloud-code", comparator_reward=.5), dict(comparator_arm="no", comparator_reward=.5)):
            with self.assertRaises(ValueError):
                router.report_outcome(FeedbackEvent(d.decision_id, .5, **event))
        self.assertEqual(router.state["arms"]["cloud-code"]["pulls"], 0)

    def test_confidential_request_cannot_be_compared_with_a_cloud_arm(self):
        router = CascadedBTUCBRouter(self.config())
        d = router.route(RouteRequest("plain", confidential=True))
        with self.assertRaises(TaintError):
            router.report_outcome(FeedbackEvent(d.decision_id, .5, comparator_arm="cloud-code", comparator_reward=.5))

    # -- configuration ---------------------------------------------------

    def test_bad_configuration_is_rejected(self):
        good = {"arms": [{"arm_id": "a", "local": True}]}
        self.assertTrue(RouterConfig.from_dict(good).arms[0].local)
        for bad in (
            {"arms": [{"arm_id": "a", "local": "false"}]}, {"arms": [{"arm_id": "a", "enabled": 1}]},
            {"arms": [{"arm_id": "a"}, {"arm_id": "a"}]}, {"arms": []}, {}, {"arms": [{"arm_id": ""}]},
            {"arms": [{"arm_id": "a", "lokal": True}]}, dict(good, discont=.9), dict(good, discount=0),
            dict(good, discount="0.9"), dict(good, taint_patterns=["("]), dict(good, max_decisions=0),
            {"arms": [{"arm_id": "a", "capability_prior": [0] * 11}]}, {"arms": [{"arm_id": "a", "quota": -1}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                RouterConfig.from_dict(bad)


if __name__ == "__main__":
    unittest.main()
