import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import math
import random
import unittest
from cascaded_bt_ucb.bradley_terry import fit_skills, win_probability


class BradleyTerryTests(unittest.TestCase):
    def test_probability(self):
        self.assertEqual(win_probability(0, 0), .5)
        self.assertAlmostEqual(win_probability(1, 0), 1 / (1 + math.exp(-1)))
        self.assertAlmostEqual(win_probability(2, 5) + win_probability(5, 2), 1)
        self.assertEqual(win_probability(1e4, 0), 1.0)

    def test_two_arms_solve_the_stationarity_equation(self):
        skills = fit_skills(["a", "b"], {"a": {"b": 7}, "b": {"a": 3}}, ridge=.5)
        self.assertAlmostEqual(skills["a"], -skills["b"], places=9)
        self.assertAlmostEqual(7 - 10 * win_probability(skills["a"], skills["b"]), .5 * skills["a"], places=8)

    def test_gradient_is_zero_at_the_fit(self):
        rng = random.Random(2)
        arms = list("abcde")
        wins = {a: {b: rng.random() * 9 for b in arms if b != a} for a in arms}
        s = fit_skills(arms, wins, ridge=1.0)
        for a in arms:
            pull = sum(wins[a][b] - (wins[a][b] + wins[b][a]) * win_probability(s[a], s[b]) for b in arms if b != a)
            self.assertAlmostEqual(pull, s[a], places=8)
        self.assertAlmostEqual(sum(s.values()), 0, places=8)

    def test_converges_to_the_true_skills(self):
        truth = {"a": 1.0, "b": .3, "c": -.2, "d": -1.1}
        errors = []
        for games in (30, 300, 30000):
            rng, wins = random.Random(3), {a: {} for a in truth}
            for a in truth:
                for b in truth:
                    if a < b:
                        won = sum(rng.random() < win_probability(truth[a], truth[b]) for _ in range(games))
                        wins[a][b], wins[b][a] = won, games - won
            fitted = fit_skills(list(truth), wins, ridge=1.0)
            errors.append(max(abs(fitted[a] - truth[a]) for a in truth))
        self.assertGreater(errors[0], errors[2])
        self.assertLess(errors[2], .03)

    def test_an_unbeaten_arm_keeps_a_finite_skill(self):
        skills = fit_skills(["a", "b"], {"a": {"b": 1e6}})
        self.assertTrue(0 < skills["a"] < 20)

    def test_no_comparisons(self):
        self.assertEqual(fit_skills(["a", "b"], {}), {"a": 0.0, "b": 0.0})
        with self.assertRaises(ValueError):
            fit_skills(["a"], {}, ridge=0)


if __name__ == "__main__":
    unittest.main()
