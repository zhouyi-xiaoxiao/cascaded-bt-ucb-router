import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import os
import subprocess
import tempfile
import unittest
from cascaded_bt_ucb import ArmConfig, CascadedBTUCBRouter, FeedbackEvent, RouteRequest, RouterConfig, StateError

FIXTURE = Path(__file__).parent / "fixtures" / "state-0.1.0.json"  # written by release 0.1.0


class StateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "state.json")

    def router(self, *arms, **settings):
        arms = arms or (ArmConfig("local-fast", local=True), ArmConfig("cloud", quota=5))
        return CascadedBTUCBRouter(RouterConfig(list(arms), state_path=self.path, **settings))

    def teach(self, router, arm=None, reward=.8):
        d = router.route(RouteRequest("plain python", preferred_arm=arm))
        router.report_outcome(FeedbackEvent(d.decision_id, reward))
        return d

    def test_round_trip(self):
        router = self.router()
        self.teach(router, "cloud")
        pending = router.route(RouteRequest("plain"))
        router.save()
        loaded = self.router()
        self.assertEqual(loaded.state, router.state)
        self.assertEqual(loaded.status(), router.status())
        self.assertTrue(loaded.report_outcome(FeedbackEvent(pending.decision_id, .5))["updated"])

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_file_is_private_to_its_owner(self):
        self.router().save()
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)

    def test_unusable_files_are_reported_and_left_alone(self):
        self.router().save()
        good = json.loads(Path(self.path).read_text())
        broken = json.loads(json.dumps(good))
        broken["arms"]["cloud"]["A"][0][0] = "x"
        narrow = json.loads(json.dumps(good))
        narrow["arms"]["cloud"]["b"] = [0.0] * 3
        cases = ("{not json", "[]", json.dumps(dict(good, schema_version=99)), json.dumps({"schema_version": 3}),
                 json.dumps(broken), json.dumps(narrow))
        for text in cases:
            Path(self.path).write_text(text)
            with self.subTest(text=text[:40]), self.assertRaises(StateError):
                self.router()
            self.assertEqual(Path(self.path).read_text(), text)

    def test_values_that_cannot_be_right_are_reported_and_left_alone(self):
        router = self.router()
        decision = self.teach(router, "cloud").decision_id
        router.save()
        good = Path(self.path).read_text()
        arm, record = ("arms", "cloud"), ("decisions", decision)
        cases = [(arm, "quota_used", value) for value in (-100, "1", None, True, float("nan"))]
        cases += [(arm, key, value) for key in ("pulls", "successes", "failures", "low_streak")
                  for value in (-1, "1", 1.5, True, None)]
        cases += [(arm, "latency_ewma", value) for value in (-1, "1")]
        cases += [(arm, "last_reward", value) for value in (-.1, 1.1, "x", True)]
        cases += [(arm, "breaker_until", -1), (arm, "prior_strength", 0), (arm, "prior_strength", -2)]
        cases += [(record, key, value) for key in ("reported", "tainted") for value in ("false", "", 0, 1, None)]
        cases += [(record, "created_at", value) for value in (None, 5, "yesterday")]
        cases += [(record, "arm_id", None), ((), "decisions", None), ((), "decisions", []),
                  ((), "bt_wins", {"cloud": {"local-fast": -1}})]
        cases += [((), "schema_version", value) for value in (True, 3.0, "3", None, [3])]
        for where, key, value in cases:
            state = json.loads(good)
            target = state
            for step in where:
                target = target[step]
            self.assertIn(key, target)
            target[key] = value
            text = json.dumps(state)
            Path(self.path).write_text(text)
            with self.subTest(key=key, value=value), self.assertRaises(StateError):
                self.router()
            self.assertEqual(Path(self.path).read_text(), text)

    def test_damaged_quota_does_not_buy_extra_calls(self):
        with self.router().transaction() as router:
            router.route(RouteRequest("plain", preferred_arm="cloud"))
        running = self.router()
        state = json.loads(Path(self.path).read_text())
        state["arms"]["cloud"]["quota_used"] = -100
        text = json.dumps(state)
        Path(self.path).write_text(text)
        with self.assertRaises(StateError), running.transaction():
            self.fail("a damaged file was accepted")
        self.assertEqual(Path(self.path).read_text(), text)
        self.assertEqual(running.status()["arms"]["cloud"]["quota_remaining"], 4)

    def test_damaged_0_1_0_values_are_reported(self):
        arms = (ArmConfig("local-fast", local=True), ArmConfig("cloud-general", quota=50))
        old = json.loads(FIXTURE.read_text())
        decision = next(iter(old["decisions"]))
        for where, key, value in ((("arms", "cloud-general"), "quota_remaining", -1),
                                  (("arms", "cloud-general"), "pulls", -1),
                                  (("decisions", decision), "verified", "false")):
            state = json.loads(json.dumps(old))
            state[where[0]][where[1]][key] = value
            text = json.dumps(state)
            Path(self.path).write_text(text)
            with self.subTest(key=key), self.assertRaises(StateError):
                self.router(*arms)
            self.assertEqual(Path(self.path).read_text(), text)

    def test_the_newest_decisions_survive_whatever_their_order_in_the_file(self):
        arms = (ArmConfig("local-fast", local=True), ArmConfig("cloud-general", quota=50))
        old = json.loads(FIXTURE.read_text())
        by_age = sorted(old["decisions"], key=lambda key: old["decisions"][key]["created_at"])
        self.assertNotEqual(list(old["decisions"]), by_age)  # 0.1.0 sorted them by id
        with self.router(*arms, max_decisions=1000).transaction() as router:
            router.load(str(FIXTURE))
            # What 0.2.0 wrote after converting such a file: schema 3, still in id order.
            router.state["decisions"] = dict(sorted(router.state["decisions"].items()))
        for source in (FIXTURE.read_text(), Path(self.path).read_text()):
            Path(self.path).write_text(source)
            router = self.router(*arms, max_decisions=12)
            with self.subTest(schema=json.loads(source)["schema_version"]):
                self.assertEqual(list(router.state["decisions"]), by_age[-12:])
                new = router.route(RouteRequest("plain")).decision_id
                self.assertEqual(list(router.state["decisions"]), by_age[-11:] + [new])
                self.assertFalse(old["decisions"][by_age[-1]]["verified"])
                self.assertTrue(router.report_outcome(FeedbackEvent(by_age[-1], .5))["updated"])
                with self.assertRaises(KeyError):
                    router.report_outcome(FeedbackEvent(by_age[0], .5))

    def test_reads_0_1_0_files_and_restores_the_prior(self):
        old = json.loads(FIXTURE.read_text())
        arms = [ArmConfig("local-fast", local=True, capability_prior=(.5,) * 10),
                ArmConfig("cloud-general", capability_prior=(.4,) * 10, quota=50)]
        config = RouterConfig(arms, discount=.97)
        migrated = CascadedBTUCBRouter(config)
        migrated.load(str(FIXTURE))
        # Replaying the same history with the corrected update has to give the same model.
        replayed = CascadedBTUCBRouter(config)
        for record in sorted(old["decisions"].values(), key=lambda item: item["created_at"]):
            if record["verified"]:
                d = replayed.route(RouteRequest("x", features=tuple(record["x"]), preferred_arm=record["arm_id"]))
                replayed.report_outcome(FeedbackEvent(d.decision_id, record["reward"]))
        for arm_id in ("local-fast", "cloud-general"):
            have, want = migrated.state["arms"][arm_id], replayed.state["arms"][arm_id]
            self.assertEqual(have["pulls"], 11)
            for i in range(10):
                self.assertAlmostEqual(have["b"][i], want["b"][i], places=9)
                for j in range(10):
                    self.assertAlmostEqual(have["A"][i][j], want["A"][i][j], places=9)
        self.assertEqual(migrated.status()["arms"]["cloud-general"]["quota_remaining"], 39)
        pending = [key for key, record in old["decisions"].items() if not record["verified"]]
        done = [key for key, record in old["decisions"].items() if record["verified"]]
        self.assertTrue(migrated.report_outcome(FeedbackEvent(pending[0], .5))["updated"])
        self.assertFalse(migrated.report_outcome(FeedbackEvent(done[0], .5))["updated"])

    def test_schema_1_keeps_the_counts(self):
        Path(self.path).write_text(json.dumps({"schema_version": 1, "arms": {"local-fast": {"pulls": 4}}}))
        router = self.router()
        self.assertEqual(router.state["schema_version"], 3)
        self.assertEqual(router.state["arms"]["local-fast"]["pulls"], 4)

    def test_changing_the_prior_keeps_the_evidence(self):
        router = self.router(ArmConfig("a", capability_prior=(.2,)))
        x = self.teach(router).feature_vector
        router.save()
        changed = self.router(ArmConfig("a", capability_prior=(.9,)), prior_strength=5.0)
        for i in range(10):
            self.assertAlmostEqual(changed.state["arms"]["a"]["A"][i][i], 5.0 + x[i] * x[i])
            self.assertAlmostEqual(changed.state["arms"]["a"]["b"][i], (4.5 if i == 0 else 0) + .8 * x[i])

    def test_arms_missing_from_the_configuration_are_kept(self):
        router = self.router()
        self.teach(router, "cloud")
        router.save()
        with self.router(ArmConfig("other")).transaction() as other:
            self.assertEqual(set(other.status()["arms"]), {"other"})
            other.route(RouteRequest("plain"))
        self.assertEqual(self.router().state["arms"]["cloud"], router.state["arms"]["cloud"])

    def test_failed_transaction_is_not_saved(self):
        self.router().save()
        before = Path(self.path).read_text()
        with self.assertRaises(RuntimeError), self.router().transaction() as router:
            self.teach(router)
            raise RuntimeError
        self.assertEqual(Path(self.path).read_text(), before)

    def test_parallel_processes_do_not_lose_updates(self):
        code = ("import sys; from cascaded_bt_ucb import *\n"
                "r = CascadedBTUCBRouter(RouterConfig([ArmConfig('a')], state_path=sys.argv[1]))\n"
                "for _ in range(10):\n"
                "    with r.transaction():\n"
                "        d = r.route(RouteRequest('plain')); r.report_outcome(FeedbackEvent(d.decision_id, .8))\n")
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
        workers = [subprocess.Popen([sys.executable, "-c", code, self.path], env=env) for _ in range(4)]
        self.assertEqual([worker.wait() for worker in workers], [0] * 4)
        self.assertEqual(self.router(ArmConfig("a")).state["arms"]["a"]["pulls"], 40)


if __name__ == "__main__":
    unittest.main()
