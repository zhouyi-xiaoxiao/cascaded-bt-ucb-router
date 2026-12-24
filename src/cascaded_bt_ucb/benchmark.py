"""Synthetic regret benchmark with a known best arm.

Every arm has a hidden linear reward ``base + sum_j w_j * (x_j - 1/2)`` that
lies in [0.15, 0.85], plus uniform noise of +-0.15, so nothing is clipped. In
the ``changing`` scenario the arms swap reward functions halfway through. All
policies see the same requests and the same noise. No learner is told anything
about the arms: each starts from an expected reward of 0.5 for every arm.
Only basic arithmetic and square roots are used, so the digits do not depend
on the platform or the Python version.
"""
from __future__ import annotations

import math
import random
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist, mean, stdev
from typing import Any, Dict, List, Sequence, Tuple

from .bandit import NEUTRAL_REWARD, CascadedBTUCBRouter
from .linalg import dot, identity, inverse, mat_vec
from .types import ArmConfig, FeedbackEvent, RouteRequest, RouterConfig

DIM = 10
ARMS = tuple(f"arm-{index}" for index in range(5))
SCENARIOS = ("stationary", "changing")


class Environment:
    """One seeded run: requests, noise and the mean reward of every arm."""

    def __init__(self, scenario: str, seed: int, rounds: int):
        rng = random.Random(seed)
        weights = [self._weights(rng) for _ in ARMS]
        self.contexts = [[1.0] + [rng.random() for _ in range(DIM - 1)] for _ in range(rounds)]
        self.noise = [(rng.random() - 0.5) * 0.3 for _ in range(rounds)]
        swapped = weights[1:] + weights[:1]
        self.means = [
            [dot(w, x) for w in (swapped if scenario == "changing" and t >= rounds // 2 else weights)]
            for t, x in enumerate(self.contexts)]

    @staticmethod
    def _weights(rng: random.Random) -> List[float]:
        base = 0.4 + 0.2 * rng.random()
        raw = [2.0 * rng.random() - 1.0 for _ in range(DIM - 1)]
        size = dot([abs(value) for value in raw], [1.0] * len(raw))
        slopes = [0.5 * value / size for value in raw]
        return [base - 0.5 * dot(slopes, [1.0] * len(slopes))] + slopes


class RouterPolicy:
    """The shipped router, driven through its public route/report_outcome calls."""

    def __init__(self, **settings: float):
        # The breaker runs on wall-clock time, which would make runs differ.
        self.router = CascadedBTUCBRouter(RouterConfig(
            [ArmConfig(name, local=True) for name in ARMS], breaker_failure_limit=0, **settings))

    def choose(self, x: Sequence[float]) -> int:
        self.decision = self.router.route(RouteRequest("synthetic", features=tuple(x)))
        return ARMS.index(self.decision.arm_id)

    def learn(self, arm: int, x: Sequence[float], reward: float) -> None:
        self.router.report_outcome(FeedbackEvent(self.decision.decision_id, reward))


class EpsilonGreedy:
    """The same ridge model per arm without a confidence bonus."""

    def __init__(self, seed: int, epsilon: float, strength: float = 2.0):
        self.rng = random.Random(seed + 1_000_003)
        self.epsilon = epsilon
        self.a = [identity(DIM, strength) for _ in ARMS]
        self.theta = [[NEUTRAL_REWARD] + [0.0] * (DIM - 1) for _ in ARMS]
        self.b = [[strength * value for value in theta] for theta in self.theta]

    def choose(self, x: Sequence[float]) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.random() * len(ARMS))
        return max(range(len(ARMS)), key=lambda arm: dot(self.theta[arm], x))

    def learn(self, arm: int, x: Sequence[float], reward: float) -> None:
        self.a[arm] = [[value + xi * xj for value, xj in zip(row, x)] for row, xi in zip(self.a[arm], x)]
        self.b[arm] = [value + reward * xi for value, xi in zip(self.b[arm], x)]
        self.theta[arm] = mat_vec(inverse(self.a[arm]), self.b[arm])


class RandomArm:
    def __init__(self, seed: int):
        self.rng = random.Random(seed + 2_000_003)

    def choose(self, x: Sequence[float]) -> int:
        return int(self.rng.random() * len(ARMS))

    def learn(self, arm: int, x: Sequence[float], reward: float) -> None:
        pass


Spec = Tuple[Any, ...]
FIXED: Spec = ("fixed",)
POLICIES: Dict[str, Spec] = {
    "router, default settings": ("router", RouterConfig.exploration, RouterConfig.discount),
    "router, 0.1.0 settings": ("router", 1.25, 0.97),
    "LinUCB without discount": ("router", 0.2, 1.0),
    "epsilon-greedy": ("epsilon", 0.05),
    "random arm": ("random",),
    "best single arm in hindsight": FIXED,
}
SWEEP: Tuple[Spec, ...] = tuple(
    ("router", exploration, discount)
    for exploration in (0.05, 0.1, 0.2, 0.4, 1.25) for discount in (0.97, 0.99, 0.995, 1.0)
) + tuple(("epsilon", epsilon) for epsilon in (0.0, 0.02, 0.05, 0.1))


def _build(spec: Spec, seed: int) -> Any:
    if spec[0] == "router":
        return RouterPolicy(exploration=spec[1], discount=spec[2])
    return EpsilonGreedy(seed, spec[1]) if spec[0] == "epsilon" else RandomArm(seed)


def regret(environment: Environment, policy: Any) -> float:
    """Sum over all rounds of the best arm's mean reward minus the chosen arm's."""
    total = 0.0
    for x, means, noise in zip(environment.contexts, environment.means, environment.noise):
        arm = policy.choose(x)
        total += max(means) - means[arm]
        policy.learn(arm, x, means[arm] + noise)
    return total


def _fixed_regret(environment: Environment) -> float:
    totals = [0.0] * len(ARMS)
    for means in environment.means:
        best = max(means)
        totals = [total + best - value for total, value in zip(totals, means)]
    return min(totals)


def _run(job: Tuple[Spec, str, int, int]) -> float:
    spec, scenario, seed, rounds = job
    environment = Environment(scenario, seed, rounds)
    return _fixed_regret(environment) if spec == FIXED else regret(environment, _build(spec, seed))


def _run_all(specs: Sequence[Spec], seeds: Sequence[int], rounds: int, jobs: int) -> Dict[Tuple[Spec, str], List[float]]:
    work = [(spec, scenario, seed, rounds) for spec in specs for scenario in SCENARIOS for seed in seeds]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            values = list(pool.map(_run, work))
    else:
        values = [_run(job) for job in work]
    runs: Dict[Tuple[Spec, str], List[float]] = {}
    for job, value in zip(work, values):
        runs.setdefault(job[:2], []).append(value)
    return runs


def student_t(df: int, level: float = 0.975) -> float:
    """Student t quantile by the Cornish-Fisher expansion (within 0.001 from df = 9)."""
    z = NormalDist().inv_cdf(level)
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def _summary(values: Sequence[float]) -> Dict[str, Any]:
    centre = mean(values)
    half = student_t(len(values) - 1) * stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": round(centre, 1), "ci95": [round(centre - half, 1), round(centre + half, 1)]}


def run_benchmark(seed: int = 0, seeds: int = 20, rounds: int = 2000, jobs: int = 1) -> Dict[str, Any]:
    """Cumulative regret (lower is better) of every policy, as mean and 95% interval over seeds."""
    runs = _run_all(list(POLICIES.values()), range(seed, seed + seeds), rounds, jobs)
    report: Dict[str, Any] = {"first_seed": seed, "seeds": seeds, "rounds": rounds,
                              "regret": {}, "router_minus": {}, "per_seed": {}}
    ours = POLICIES["router, default settings"]
    for scenario in SCENARIOS:
        report["regret"][scenario] = {name: _summary(runs[spec, scenario]) for name, spec in POLICIES.items()}
        # Paired by seed: both policies saw the same requests and noise.
        report["router_minus"][scenario] = {
            name: _summary([a - b for a, b in zip(runs[ours, scenario], runs[spec, scenario])])
            for name, spec in POLICIES.items() if spec != ours}
        report["per_seed"][scenario] = {
            name: " ".join(f"{value:.1f}" for value in runs[spec, scenario]) for name, spec in POLICIES.items()}
    return report


def run_sweep(seed: int = 1000, seeds: int = 6, rounds: int = 2000, jobs: int = 1) -> List[Dict[str, Any]]:
    """Mean regret of every candidate setting, best first by the sum of both scenarios."""
    runs = _run_all(SWEEP, range(seed, seed + seeds), rounds, jobs)
    rows = []
    for spec in SWEEP:
        scores = {scenario: mean(runs[spec, scenario]) for scenario in SCENARIOS}
        rows.append({"policy": spec[0], "settings": list(spec[1:]), "sum": round(sum(scores.values()), 1),
                     **{scenario: round(value, 1) for scenario, value in scores.items()}})
    return sorted(rows, key=lambda row: row["sum"])


def format_markdown(report: Dict[str, Any]) -> str:
    def cell(value: Dict[str, Any]) -> str:
        return f"{value['mean']:.1f} [{value['ci95'][0]:.1f}, {value['ci95'][1]:.1f}]"

    lines = ["| Policy | Stationary | Changing |", "| --- | --- | --- |"]
    for name in POLICIES:
        lines.append(f"| {name} | " + " | ".join(cell(report["regret"][s][name]) for s in SCENARIOS) + " |")
    return "\n".join(lines)
