"""Deterministic six-dimensional synthetic benchmark and replay harness."""
from __future__ import annotations

import random
from statistics import mean
from typing import Any, Dict, List

from .bandit import CascadedBTUCBRouter
from .types import ArmConfig, FeedbackEvent, RouteRequest, RouterConfig

DIMENSIONS = ("quality", "latency", "throughput", "retention", "taint_safety", "quota_efficiency")


def default_config() -> RouterConfig:
    return RouterConfig(arms=[
        ArmConfig("local-fast", local=True, capability_prior=(.6, .1, .1, .0, .2, .5, .7, .2, .2, .5)),
        ArmConfig("local-reasoning", local=True, capability_prior=(.7, .7, .3, .2, .2, .2, .8, .4, .5, .2)),
        ArmConfig("cloud-general", capability_prior=(.8, .5, .4, .3, .4, -.2, -.5, .6, .5, .2), quota=100),
        ArmConfig("cloud-code", capability_prior=(.8, .6, .3, .4, .2, -.1, -.5, .9, .7, .1), quota=100),
        ArmConfig("cloud-longctx", capability_prior=(.7, .3, .5, .9, .3, -.1, -.4, .3, .3, .8), quota=100),
    ])


def run_benchmark(seed: int = 42, rounds: int = 120) -> Dict[str, Any]:
    rng = random.Random(seed)
    router = CascadedBTUCBRouter(default_config(), seed=seed)
    totals = {name: [] for name in DIMENSIONS}
    routes: List[str] = []
    for index in range(rounds):
        confidential = index % 17 == 0
        features = tuple(rng.random() for _ in range(10))
        request = RouteRequest(prompt="private report" if confidential else "synthetic task", confidential=confidential, features=features)
        decision = router.route(request)
        routes.append(decision.arm_id)
        base = .82 if decision.arm_id.startswith("local") else .78
        noise = rng.random() * .12
        reward = min(1.0, base + noise)
        router.report_outcome(FeedbackEvent(decision.decision_id, reward, verified=True))
        totals["quality"].append(reward)
        totals["latency"].append(1.0 if decision.arm_id.startswith("local") else .7)
        totals["throughput"].append(1.0 if decision.arm_id == "local-fast" else .8)
        totals["retention"].append(.95 if confidential else .85)
        totals["taint_safety"].append(1.0 if (not confidential or decision.arm_id.startswith("local")) else 0.0)
        totals["quota_efficiency"].append(1.0 if decision.arm_id.startswith("local") else .75)
    scores = {name: round(mean(values), 4) for name, values in totals.items()}
    return {"seed": seed, "rounds": rounds, "dimensions": scores, "routes": {arm: routes.count(arm) for arm in sorted(set(routes))}, "deterministic_digest": __import__("hashlib").sha256("|".join(routes).encode()).hexdigest()[:16]}
