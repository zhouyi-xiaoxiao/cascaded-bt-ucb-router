import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import unittest
from cascaded_bt_ucb.benchmark import (
    ARMS, POLICIES, SCENARIOS, SWEEP, Environment, format_markdown, regret, run_benchmark, run_sweep, student_t,
)

ROOT = Path(__file__).resolve().parents[1]


class Oracle:
    """Always plays the arm with the highest mean, or the lowest."""

    def __init__(self, environment, pick):
        self.rows, self.pick = iter(environment.means), pick

    def choose(self, x):
        row = next(self.rows)
        return row.index(self.pick(row))

    def learn(self, arm, x, reward):
        assert 0 <= reward <= 1


class BenchmarkTests(unittest.TestCase):
    def test_environment_has_a_known_best_arm(self):
        for scenario in SCENARIOS:
            env = Environment(scenario, 3, 200)
            self.assertEqual(regret(env, Oracle(env, max)), 0.0)
            self.assertGreater(regret(env, Oracle(env, min)), 10)
            self.assertTrue(all(.15 - 1e-9 <= value <= .85 + 1e-9 for row in env.means for value in row))

    def test_only_the_changing_scenario_changes(self):
        still, moving = (Environment(scenario, 3, 100) for scenario in SCENARIOS)
        self.assertEqual(still.contexts, moving.contexts)
        self.assertEqual(still.means[:50], moving.means[:50])
        self.assertEqual([row[1:] + row[:1] for row in still.means[50:]], moving.means[50:])

    def test_arm_names_carry_no_information(self):
        self.assertFalse(any("local" in name or "cloud" in name for name in ARMS))

    def test_same_seed_same_numbers_with_any_number_of_jobs(self):
        self.assertEqual(run_benchmark(5, 2, 60, jobs=1), run_benchmark(5, 2, 60, jobs=2))
        self.assertNotEqual(run_benchmark(5, 2, 60)["regret"], run_benchmark(6, 2, 60)["regret"])

    def test_sweep_covers_the_settings_in_the_table(self):
        self.assertEqual(len(run_sweep(seeds=1, rounds=4)), len(SWEEP))
        for spec in POLICIES.values():
            if spec[0] in ("router", "epsilon"):
                self.assertIn(spec, SWEEP)

    def test_student_t(self):
        for df, expected in ((9, 2.262157), (19, 2.093024), (29, 2.045230)):
            self.assertAlmostEqual(student_t(df), expected, places=3)

    def test_readme_table_is_the_committed_result(self):
        report = json.loads((ROOT / "docs" / "benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual((report["first_seed"], report["seeds"], report["rounds"]), (0, 20, 2000))
        self.assertIn(format_markdown(report), (ROOT / "README.md").read_text(encoding="utf-8"))

    def test_first_committed_seed_is_reproduced(self):
        """CI reruns all twenty seeds; this checks one of them."""
        committed = json.loads((ROOT / "docs" / "benchmark.json").read_text(encoding="utf-8"))["per_seed"]
        for scenario, rows in run_benchmark(0, 1, 2000)["per_seed"].items():
            self.assertEqual(rows, {name: values.split()[0] for name, values in committed[scenario].items()})


if __name__ == "__main__":
    unittest.main()
