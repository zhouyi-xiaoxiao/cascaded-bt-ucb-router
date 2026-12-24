import sys
from pathlib import Path
SRC = str(Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, SRC)
import json
import os
import subprocess
import tempfile
import unittest
from cascaded_bt_ucb import RouterConfig, __version__
from cascaded_bt_ucb.defaults import default_config


class CLITests(unittest.TestCase):
    """Every call is a separate process, as in real use."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_cli(self, *args, code=0, stdin=None):
        result = subprocess.run([sys.executable, "-m", "cascaded_bt_ucb.cli", *args], capture_output=True, text=True,
                                input=stdin, cwd=self.folder, env=dict(os.environ, PYTHONPATH=SRC))
        self.assertEqual(result.returncode, code, result.stderr)
        if code:
            self.assertNotIn("Traceback", result.stderr)
            return result.stderr
        return result.stdout

    def json_cli(self, *args, **options):
        return json.loads(self.run_cli(*args, **options))

    def test_route_feedback_route_learns_across_processes(self):
        config = {"arms": [{"arm_id": "a", "capability_prior": [.5]}, {"arm_id": "b", "capability_prior": [.45]}],
                  "exploration": 0}
        (self.folder / "c.json").write_text(json.dumps(config))
        files = ("--config", "c.json", "--state", "s.json")
        first = self.json_cli("route", *files, "hello")
        self.assertEqual(first["arm_id"], "a")
        before = self.json_cli("status", *files)["arms"]["a"]["theta"][0]
        report = self.json_cli("feedback", *files, first["decision_id"], "--reward", "0", "--verified", "--latency", "2")
        self.assertTrue(report["updated"])
        after = self.json_cli("status", *files)["arms"]["a"]
        self.assertLess(after["theta"][0], before)
        self.assertEqual((after["pulls"], after["latency_ewma"]), (1, 2.0))
        self.assertEqual(self.json_cli("route", *files, "hello")["arm_id"], "b")

    def test_feedback_needs_verified_to_learn(self):
        decision = self.json_cli("route", "--state", "s.json", "hello")["decision_id"]
        report = self.json_cli("feedback", "--state", "s.json", decision, "--reward", "1")
        self.assertEqual(report, {"updated": False, "reason": "unverified"})

    def test_init_config_round_trip(self):
        self.assertEqual(self.run_cli("init-config", "c.json").strip(), "c.json")
        self.assertEqual(RouterConfig.from_file(str(self.folder / "c.json")), default_config())
        self.assertIn("exists", self.run_cli("init-config", "c.json", code=1).lower())
        self.run_cli("init-config", "c.json", "--force")

    def test_quota_is_counted_across_processes_and_can_be_refilled(self):
        (self.folder / "c.json").write_text(json.dumps({"arms": [{"arm_id": "a", "quota": 1}], "state_path": "s.json"}))
        self.run_cli("route", "--config", "c.json", "hello")
        self.assertIn("out of quota", self.run_cli("route", "--config", "c.json", "hello", code=1))
        self.run_cli("refill", "--config", "c.json")
        self.run_cli("route", "--config", "c.json", "hello")

    def test_state_path_in_the_configuration_is_used_unless_state_is_given(self):
        self.run_cli("route", "hello")
        self.assertEqual(list(self.folder.iterdir()), [])
        (self.folder / "c.json").write_text(json.dumps({"arms": [{"arm_id": "a"}], "state_path": "from-config.json"}))
        self.run_cli("route", "--config", "c.json", "hello")
        before = (self.folder / "from-config.json").read_text()
        self.run_cli("route", "--config", "c.json", "--state", "given.json", "hello")
        self.assertTrue((self.folder / "given.json").exists())
        self.assertEqual((self.folder / "from-config.json").read_text(), before)

    def test_prompt_from_standard_input(self):
        self.assertTrue(self.json_cli("route", "-", stdin="password: x")["tainted"])

    def test_errors_are_one_line(self):
        (self.folder / "bad.json").write_text("{")
        (self.folder / "cloud.json").write_text(json.dumps({"arms": [{"arm_id": "a"}]}))
        for args, text in (
            (("route", "--state", "bad.json", "x"), "not valid JSON"), (("route", "--config", "bad.json", "x"), "not valid JSON"),
            (("route", "--config", "missing.json", "x"), "cannot read"), (("status", "--state", "missing.json"), "no state file"),
            (("feedback", "x", "--reward", "1"), "needs --state"), (("feedback", "--state", "s.json", "x", "--reward", "1"), "unknown"),
            (("route", "--config", "cloud.json", "--confidential", "x"), "no local arm"),
            (("compact", "cloud.json", "--summary", "x"), "list of message objects"),
        ):
            with self.subTest(args=args):
                self.assertIn(text, self.run_cli(*args, code=1))
        self.assertEqual((self.folder / "bad.json").read_text(), "{")

    def test_compact(self):
        messages = [{"role": "user", "content": "x" * 400} for _ in range(8)]
        (self.folder / "m.json").write_text(json.dumps(messages))
        result = self.json_cli("compact", "m.json", "--summary", "facts from earlier turns", "--context-limit", "500")
        self.assertTrue(result["compacted"])

    def test_help_and_version(self):
        self.assertIn("feedback", self.run_cli("--help"))
        self.assertEqual(self.run_cli("--version").strip(), __version__)


if __name__ == "__main__":
    unittest.main()
