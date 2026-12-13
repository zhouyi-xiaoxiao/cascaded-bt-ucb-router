"""Cascaded Bradley-Terry calibrated, prior-anchored discounted LinUCB router."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .taint import TaintError, TaintFinding, TaintResult, TaintScanner
from .types import ArmConfig, FeedbackEvent, RouteDecision, RouteRequest, RouterConfig

SCHEMA_VERSION = 2


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identity(n: int, scale: float = 1.0) -> List[List[float]]:
    return [[scale if i == j else 0.0 for j in range(n)] for i in range(n)]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _solve(a: List[List[float]], b: Sequence[float]) -> List[float]:
    n = len(b)
    aug = [list(row) + [float(b[i])] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[pivot][col] += 1e-9
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= divisor
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _quad_inverse(a: List[List[float]], x: Sequence[float]) -> float:
    solved = _solve(a, x)
    return max(0.0, _dot(x, solved))


class CascadedBTUCBRouter:
    """Thread-safe router with taint pinning, quota barriers and atomic state."""

    def __init__(self, config: RouterConfig, scanner: Optional[TaintScanner] = None, seed: int = 0):
        self.config = config
        self.scanner = scanner or TaintScanner(TaintPolicyForConfig(config))
        self._lock = threading.RLock()
        self._rng_state = int(seed) & 0xFFFFFFFF
        self.state = self._new_state()
        if config.state_path:
            self.load(config.state_path)

    def _new_state(self) -> Dict[str, Any]:
        arms = {}
        for arm in self.config.arms:
            prior = list(arm.capability_prior) or [0.0] * self.config.context_dim
            if len(prior) != self.config.context_dim:
                prior = (prior + [0.0] * self.config.context_dim)[:self.config.context_dim]
            arms[arm.arm_id] = {
                "A": _identity(self.config.context_dim, self.config.prior_strength),
                "b": [self.config.prior_strength * value for value in prior],
                "theta0": prior, "pulls": 0, "successes": 0, "failures": 0,
                "latency_ewma": 1.0, "quota_remaining": arm.quota,
                "breaker_until": 0.0, "last_reward": None, "bt_skill": 0.0,
            }
        return {"schema_version": SCHEMA_VERSION, "arms": arms, "decisions": {}, "comparisons": [], "updated_at": _utc()}

    def _features(self, request: RouteRequest) -> List[float]:
        if request.features:
            values = list(float(v) for v in request.features)
        else:
            text = request.prompt.lower()
            values = [
                1.0, float(any(x in text for x in ("prove", "theorem", "math"))),
                float(any(x in text for x in ("secret", "private", "confidential"))),
                float(any(x in text for x in ("refactor", "architecture", "design"))),
                float(any(x in text for x in ("email", "memo", "summary"))),
                float(len(text) > 4000), float(request.confidential),
                float(any(x in text for x in ("code", "python", "bug"))),
                float(any(x in text for x in ("exact", "json", "schema"))),
                min(1.0, len(text) / 10000.0),
            ]
        return (values + [0.0] * self.config.context_dim)[:self.config.context_dim]

    def _available(self, arm: ArmConfig, now: float) -> bool:
        item = self.state["arms"][arm.arm_id]
        return arm.enabled and item.get("breaker_until", 0.0) <= now and (item.get("quota_remaining") is None or item["quota_remaining"] > 0)

    def _score(self, arm: ArmConfig, x: Sequence[float]) -> float:
        item = self.state["arms"][arm.arm_id]
        theta = _solve(item["A"], item["b"])
        uncertainty = math.sqrt(_quad_inverse(item["A"], x))
        quota = item.get("quota_remaining")
        barrier = 0.0 if quota is None else (0.35 if quota < 0.25 else 0.0)
        latency_penalty = min(0.5, float(item.get("latency_ewma", 1.0)) / 100.0)
        return _dot(theta, x) + self.config.exploration * uncertainty - barrier - latency_penalty + 0.05 * float(item.get("bt_skill", 0.0))

    def route(self, request: RouteRequest) -> RouteDecision:
        with self._lock:
            result = self.scanner.scan(request.prompt)
            if request.confidential and not result.tainted:
                result = TaintResult(True, [TaintFinding("explicit-confidential", "request flag")])
            now = time.time()
            arms = self.config.enabled_arms()
            pinned = self.scanner.choose_arm(result, arms) if result.tainted else None
            if pinned is None:
                if request.preferred_arm and any(a.arm_id == request.preferred_arm and self._available(a, now) for a in arms):
                    chosen = next(a for a in arms if a.arm_id == request.preferred_arm)
                    reason, fallback = "preferred", False
                else:
                    candidates = [a for a in arms if self._available(a, now)]
                    if not candidates:
                        candidates = [a for a in arms if a.enabled]
                        if not candidates:
                            raise RuntimeError("no enabled arms")
                    x = self._features(request)
                    chosen = max(candidates, key=lambda arm: self._score(arm, x))
                    reason, fallback = "linucb", False
            else:
                chosen, reason, fallback = pinned, "taint-local-pin", False
            x = self._features(request)
            decision_id = uuid.uuid4().hex
            decision = RouteDecision(decision_id, chosen.arm_id, reason, result.tainted, self._score(chosen, x), tuple(x), _utc(), fallback, {"finding_kinds": [f.kind for f in result.findings]})
            self.state["decisions"][decision_id] = {"arm_id": chosen.arm_id, "x": x, "created_at": decision.created_at, "reward": None, "verified": False}
            self.state["updated_at"] = _utc()
            return decision

    def report_outcome(self, event: FeedbackEvent) -> Dict[str, Any]:
        with self._lock:
            rec = self.state["decisions"].get(event.decision_id)
            if not rec:
                raise KeyError("unknown decision_id")
            reward = max(0.0, min(1.0, float(event.reward)))
            if not event.verified:
                return {"updated": False, "reason": "unverified"}
            arm_id = rec["arm_id"]
            item = self.state["arms"][arm_id]
            gamma = self.config.discount
            item["A"] = [[gamma * value for value in row] for row in item["A"]]
            item["b"] = [gamma * value for value in item["b"]]
            x = rec["x"]
            for i in range(self.config.context_dim):
                item["b"][i] += reward * x[i]
                for j in range(self.config.context_dim):
                    item["A"][i][j] += x[i] * x[j]
            item["pulls"] += 1
            item["successes"] += int(reward >= 0.5)
            item["failures"] += int(reward < 0.5)
            item["last_reward"] = reward
            rec["reward"], rec["verified"] = reward, True
            if reward < 0.25:
                item["breaker_until"] = max(float(item.get("breaker_until", 0.0)), time.time() + self.config.breaker_cooldown_s) if item["failures"] % self.config.breaker_failure_limit == 0 else item.get("breaker_until", 0.0)
            if event.comparator_arm and event.comparator_arm in self.state["arms"]:
                other = self.state["arms"][event.comparator_arm]
                delta = reward - float(other.get("last_reward") if other.get("last_reward") is not None else 0.5)
                item["bt_skill"] = float(item.get("bt_skill", 0.0)) + 0.1 * delta
                other["bt_skill"] = float(other.get("bt_skill", 0.0)) - 0.1 * delta
                self.state["comparisons"].append({"winner": arm_id if delta >= 0 else event.comparator_arm, "loser": event.comparator_arm if delta >= 0 else arm_id, "delta": delta})
            quota = item.get("quota_remaining")
            if quota is not None:
                item["quota_remaining"] = max(0.0, quota - 1.0)
            self.state["updated_at"] = _utc()
            return {"updated": True, "arm_id": arm_id, "reward": reward}

    def save(self, path: Optional[str] = None) -> None:
        target = path or self.config.state_path
        if not target:
            return
        directory = os.path.dirname(os.path.abspath(target)) or "."
        os.makedirs(directory, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".router-state-", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.state, handle, indent=2, sort_keys=True)
                handle.flush(); os.fsync(handle.fileno())
            os.replace(temp, target)
        finally:
            if os.path.exists(temp): os.unlink(temp)

    def load(self, path: str) -> None:
        try:
            with open(path, encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, ValueError, TypeError):
            return
        if value.get("schema_version") != SCHEMA_VERSION:
            value = self._migrate(value)
        fresh = self._new_state()
        fresh.update({k: v for k, v in value.items() if k in fresh})
        for arm_id, item in fresh["arms"].items():
            if arm_id in value.get("arms", {}):
                item.update(value["arms"][arm_id])
        self.state = fresh

    def _migrate(self, value: Dict[str, Any]) -> Dict[str, Any]:
        migrated = self._new_state()
        for arm_id, old in (value.get("arms") or {}).items():
            if arm_id in migrated["arms"]:
                target = migrated["arms"][arm_id]
                target["pulls"] = int(old.get("pulls", 0))
                target["last_reward"] = old.get("last_reward")
                if isinstance(old.get("b"), list) and len(old["b"]) == self.config.context_dim:
                    target["b"] = [float(x) for x in old["b"]]
        migrated["decisions"] = dict(value.get("decisions") or {})
        migrated["updated_at"] = _utc()
        return migrated

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {"schema_version": self.state["schema_version"], "arms": {k: {"pulls": v["pulls"], "successes": v["successes"], "failures": v["failures"], "breaker_until": v["breaker_until"], "quota_remaining": v["quota_remaining"], "bt_skill": v["bt_skill"]} for k, v in self.state["arms"].items()}, "decisions": len(self.state["decisions"])}


def TaintPolicyForConfig(config: RouterConfig):
    from .taint import TaintPolicy
    return TaintPolicy(local_arm_ids=[a.arm_id for a in config.local_arms()], custom_patterns=config.taint_patterns)
