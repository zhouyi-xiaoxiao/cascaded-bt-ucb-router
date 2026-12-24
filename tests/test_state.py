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
