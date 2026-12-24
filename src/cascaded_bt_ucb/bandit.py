"""Prior-anchored discounted LinUCB router with a Bradley-Terry term."""
from __future__ import annotations

import math
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .bradley_terry import fit_skills, win_probability
from .linalg import Matrix, dot, identity, inverse, mat_vec
from .state import StateError, read_state, state_lock, write_state
from .taint import TaintError, TaintFinding, TaintPolicy, TaintResult, TaintScanner
from .types import ArmConfig, FeedbackEvent, RouteDecision, RouteRequest, RouterConfig, is_finite_number

SCHEMA_VERSION = 3
NEUTRAL_REWARD = 0.5
MAX_FEATURE = 1e6  # keeps the matrices well inside float range
LOW_REWARD = 0.25
LATENCY_SMOOTHING = 0.2
LATENCY_COST_PER_SECOND = 0.01
LATENCY_COST_CAP = 0.5
QUOTA_BARRIER = 0.35
QUOTA_BARRIER_FRACTION = 0.25


class NoAvailableArmError(RuntimeError):
    """Raised when every enabled arm is out of quota or has an open breaker."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite(value: Any, name: str, limit: float = math.inf) -> float:
    if not is_finite_number(value):
        raise ValueError(f"{name} must be a finite number")
    if abs(value) > limit:
        raise ValueError(f"{name} must be between {-limit:g} and {limit:g}")
    return float(value)


def _amount(value: Any, name: str, limit: float = math.inf) -> float:
    number = _finite(value, name, limit)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _count(value: Any, name: str) -> int:
    _amount(value, name)
    if not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number")
    return value


def _flag(value: Any, name: str) -> bool:
    # bool("false") is True and bool("") is False; neither may be guessed at.
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


class CascadedBTUCBRouter:
    """Chooses an arm per request and learns from verified outcomes.

    The router never sends a prompt anywhere. It returns the arm to use.
    """

    def __init__(self, config: RouterConfig, scanner: Optional[TaintScanner] = None):
        config.validate()
        self.config = config
        self.scanner = scanner or TaintScanner(TaintPolicy(
            local_arm_ids=[arm.arm_id for arm in config.local_arms()], custom_patterns=config.taint_patterns))
        self._lock = threading.RLock()
        self._solved: Dict[str, Tuple[Matrix, List[float], Matrix, List[float]]] = {}
        self.state = self._new_state()
        self.refresh()

    # -- state -----------------------------------------------------------

    def _prior(self, arm: ArmConfig) -> List[float]:
        prior = [float(value) for value in arm.capability_prior] or [NEUTRAL_REWARD]
        return prior + [0.0] * (self.config.context_dim - len(prior))

    def _new_arm(self, theta0: List[float]) -> Dict[str, Any]:
        strength = self.config.prior_strength
        return {
            "A": identity(self.config.context_dim, strength), "b": [strength * value for value in theta0],
            "theta0": theta0, "prior_strength": strength,
            "pulls": 0, "successes": 0, "failures": 0, "low_streak": 0, "last_reward": None,
            "latency_ewma": None, "quota_used": 0.0, "breaker_until": 0.0, "bt_skill": 0.0,
        }

    def _new_state(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "arms": {arm.arm_id: self._new_arm(self._prior(arm)) for arm in self.config.arms},
            "decisions": {}, "bt_wins": {}, "updated_at": _utc(),
        }

    def save(self, path: Optional[str] = None) -> None:
        target = path or self.config.state_path
        if target:
            with self._lock:
                write_state(target, self.state)

    def load(self, path: str) -> None:
        """Replace the in-memory state; raises StateError and changes nothing if the file is unusable."""
        value = read_state(path)
        version = value.get("schema_version")
        # True == 1, and schema 1 has no quota or decisions: a mistyped version would drop both.
        if type(version) is not int or version not in (1, 2, SCHEMA_VERSION):
            raise StateError(f"state file {path} has schema version {version!r}; this release reads 1 to {SCHEMA_VERSION}")
        try:
            state = self._restore(value, version)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise StateError(f"state file {path} is damaged or does not match the configuration: {exc}") from exc
        with self._lock:
            self.state = state

    def _restore(self, value: Dict[str, Any], version: int) -> Dict[str, Any]:
        state = self._new_state()
        configured = {arm.arm_id: arm for arm in self.config.arms}
        # Arms missing from this configuration are kept, so that running once
        # with the wrong configuration does not erase what they learned.
        for arm_id, raw in value["arms"].items():
            state["arms"][arm_id] = self._restore_arm(raw, version, configured.get(arm_id))
        decisions = [] if version == 1 else [
            (decision_id, self._restore_decision(raw, version)) for decision_id, raw in value["decisions"].items()]
        # 0.1.0 wrote decisions in id order, and 0.2.0 kept that order when it
        # converted a file. The oldest are dropped first, so sort by age.
        decisions.sort(key=lambda pair: datetime.fromisoformat(pair[1]["created_at"]))
        state["decisions"] = dict(decisions[-self.config.max_decisions:])
        state["updated_at"] = value.get("updated_at")
        if version == SCHEMA_VERSION:
            state["bt_wins"] = {str(a): {str(b): _amount(n, "bt_wins") for b, n in row.items()}
                                for a, row in value["bt_wins"].items()}
        return state

    def _restore_decision(self, raw: Dict[str, Any], version: int) -> Dict[str, Any]:
        if not isinstance(raw["arm_id"], str):
            raise ValueError("arm_id must be a string")
        return {
            "arm_id": raw["arm_id"], "x": self._vector(raw["x"], "x"), "created_at": raw["created_at"],
            # 0.1.0 did not store the taint flag: treat the unknown as confidential.
            "tainted": True if version == 2 else _flag(raw["tainted"], "tainted"),
            "reported": _flag(raw["verified"], "verified") if version == 2 else _flag(raw["reported"], "reported"),
        }

    def _vector(self, raw: Any, name: str) -> List[float]:
        if not isinstance(raw, list) or len(raw) != self.config.context_dim:
            raise ValueError(f"{name} does not have {self.config.context_dim} entries")
        return [_finite(value, name) for value in raw]

    def _restore_arm(self, raw: Dict[str, Any], version: int, arm: Optional[ArmConfig]) -> Dict[str, Any]:
        last_reward = raw.get("last_reward") if version == 1 else raw["last_reward"]
        if last_reward is not None:
            last_reward = _amount(last_reward, "last_reward", 1.0)
        if version == 1:
            item = self._new_arm(self._prior(arm) if arm else [0.0] * self.config.context_dim)
            item.update(pulls=_count(raw.get("pulls", 0), "pulls"), last_reward=last_reward)
            return item
        old_theta0 = self._vector(raw["theta0"], "theta0")
        theta0 = self._prior(arm) if arm else old_theta0
        item = self._new_arm(theta0)
        for key in ("pulls", "successes", "failures"):
            item[key] = _count(raw[key], key)
        item["last_reward"] = last_reward
        item["breaker_until"] = _amount(raw["breaker_until"], "breaker_until")
        if len(raw["A"]) != self.config.context_dim:
            raise ValueError(f"A does not have {self.config.context_dim} rows")
        a, b = [self._vector(row, "A") for row in raw["A"]], self._vector(raw["b"], "b")
        strength = self.config.prior_strength
        if version == 2:
            # 0.1.0 let the prior shrink to discount**pulls of itself. The file
            # does not say which discount; 0.97 was the default. If it was
            # higher, the restored prior is somewhat too strong, never too weak.
            held = strength * min(self.config.discount, 0.97) ** item["pulls"]
            remaining = raw["quota_remaining"]
            if remaining is not None:
                remaining = _amount(remaining, "quota_remaining")
                if arm and arm.quota is not None:
                    item["quota_used"] = max(0.0, arm.quota - remaining)
        else:
            held = _amount(raw["prior_strength"], "prior_strength")
            if not held:
                raise ValueError("prior_strength must be positive")
            item["low_streak"] = _count(raw["low_streak"], "low_streak")
            item["quota_used"] = _amount(raw["quota_used"], "quota_used")
            item["bt_skill"] = _finite(raw["bt_skill"], "bt_skill")
            if raw["latency_ewma"] is not None:
                item["latency_ewma"] = _amount(raw["latency_ewma"], "latency_ewma")
        # Swap the prior held by the file for the configured one, keeping the evidence.
        for i in range(self.config.context_dim):
            a[i][i] += strength - held
            b[i] += strength * theta0[i] - held * old_theta0[i]
        inverse(a)
        item["A"], item["b"] = a, b
        return item

    def refresh(self) -> None:
        """Reload ``state_path`` if it is set and the file exists."""
        path = self.config.state_path
        if path and os.path.exists(path):
            self.load(path)

    @contextmanager
    def transaction(self) -> Iterator["CascadedBTUCBRouter"]:
        """Reload ``state_path``, run the body, save; other processes wait meanwhile.

        Nothing is saved if the body raises. Without a ``state_path`` this only
        takes the in-process lock.
        """
        path = self.config.state_path
        with self._lock:
            if not path:
                yield self
                return
            with state_lock(path):
                self.refresh()
                yield self
                self.save(path)

    # -- scoring ---------------------------------------------------------

    def _features(self, request: RouteRequest) -> List[float]:
        dim = self.config.context_dim
        if request.features:
            if len(request.features) > dim:
                raise ValueError(f"at most {dim} features are supported")
            values = [_finite(value, "features", MAX_FEATURE) for value in request.features]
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
        return (values + [0.0] * dim)[:dim]

    def _quota_remaining(self, arm: ArmConfig) -> Optional[float]:
        return None if arm.quota is None else max(0.0, arm.quota - self.state["arms"][arm.arm_id]["quota_used"])

    def _available(self, arm: ArmConfig, now: float) -> bool:
        remaining = self._quota_remaining(arm)
        return (arm.enabled and self.state["arms"][arm.arm_id]["breaker_until"] <= now
                and (remaining is None or remaining > 0))

    def _solve(self, arm_id: str) -> Tuple[Matrix, List[float]]:
        """Return (inverse of A, theta), recomputed only when A or b was replaced."""
        item = self.state["arms"][arm_id]
        cached = self._solved.get(arm_id)
        if cached is None or cached[0] is not item["A"] or cached[1] is not item["b"]:
            inv = inverse(item["A"])
            cached = (item["A"], item["b"], inv, mat_vec(inv, item["b"]))
            self._solved[arm_id] = cached
        return cached[2], cached[3]

    def _bt_term(self, arm_id: str) -> float:
        if not self.state["bt_wins"]:
            return 0.0
        skills = {arm.arm_id: self.state["arms"][arm.arm_id]["bt_skill"] for arm in self.config.arms}
        chances = [win_probability(skills[arm_id], skill) for other, skill in skills.items() if other != arm_id]
        return self.config.bt_weight * (math.fsum(chances) / len(chances) - 0.5) if chances else 0.0

    def _score(self, arm: ArmConfig, x: Sequence[float]) -> float:
        item = self.state["arms"][arm.arm_id]
        inv, theta = self._solve(arm.arm_id)
        width = math.sqrt(max(0.0, dot(x, mat_vec(inv, x))))
        barrier = 0.0
        if arm.quota:
            left = self._quota_remaining(arm) / arm.quota
            barrier = QUOTA_BARRIER * max(0.0, 1.0 - left / QUOTA_BARRIER_FRACTION)
        latency = min(LATENCY_COST_CAP, LATENCY_COST_PER_SECOND * (item["latency_ewma"] or 0.0))
        return dot(theta, x) + self.config.exploration * width + self._bt_term(arm.arm_id) - barrier - latency

    # -- routing and learning --------------------------------------------

    def route(self, request: RouteRequest) -> RouteDecision:
        """Pick an arm.

        A confidential request only ever gets a local arm. If none is
        available the call raises TaintError and nothing is recorded.
        """
        with self._lock:
            result = self.scanner.scan(request.prompt)
            if request.confidential and not result.tainted:
                result = TaintResult(True, [TaintFinding("explicit-confidential", "request flag")])
            x = self._features(request)
            now = time.time()
            pool = self.config.enabled_arms()
            if result.tainted:
                pool = [arm for arm in self.scanner.local_arms(pool) if arm.local]
            candidates = [arm for arm in pool if self._available(arm, now)]
            if not candidates:
                if result.tainted:
                    raise TaintError("confidential request and no local arm is available")
                raise NoAvailableArmError("every enabled arm is out of quota or has an open breaker")
            preferred = [arm for arm in candidates if arm.arm_id == request.preferred_arm]
            chosen = preferred[0] if preferred else max(candidates, key=lambda arm: self._score(arm, x))
            reason = "taint-local-pin" if result.tainted else "preferred" if preferred else "linucb"
            decision = RouteDecision(
                uuid.uuid4().hex, chosen.arm_id, reason, result.tainted, self._score(chosen, x), tuple(x), _utc(),
                bool(request.preferred_arm and not preferred), {"finding_kinds": [f.kind for f in result.findings]})
            decisions = self.state["decisions"]
            decisions[decision.decision_id] = {
                "arm_id": chosen.arm_id, "x": x, "created_at": decision.created_at,
                "tainted": result.tainted, "reported": False,
            }
            while len(decisions) > self.config.max_decisions:
                del decisions[next(iter(decisions))]
            self.state["arms"][chosen.arm_id]["quota_used"] += 1.0
            self.state["updated_at"] = decision.created_at
            return decision

    def report_outcome(self, event: FeedbackEvent) -> Dict[str, Any]:
        """Learn from one verified outcome. Each decision is learned from at most once."""
        with self._lock:
            record = self.state["decisions"].get(event.decision_id)
            if record is None:
                raise KeyError("unknown or expired decision_id")
            reward = max(0.0, min(1.0, _finite(event.reward, "reward")))
            latency = None if event.latency_s is None else _finite(event.latency_s, "latency_s")
            if latency is not None and latency < 0:
                raise ValueError("latency_s must not be negative")
            versus = self._comparison(event, record)
            if not event.verified:
                return {"updated": False, "reason": "unverified"}
            if record["reported"]:
                return {"updated": False, "reason": "already reported"}
            arm_id = record["arm_id"]
            item = self.state["arms"][arm_id]
            self._learn(item, record["x"], reward)
            item["pulls"] += 1
            item["successes" if reward >= 0.5 else "failures"] += 1
            item["last_reward"] = reward
            item["low_streak"] = item["low_streak"] + 1 if reward < LOW_REWARD else 0
            limit = self.config.breaker_failure_limit
            if limit and item["low_streak"] >= limit:
                item["breaker_until"] = time.time() + self.config.breaker_cooldown_s
                item["low_streak"] = 0
            if latency is not None:
                old = item["latency_ewma"]
                item["latency_ewma"] = latency if old is None else old + LATENCY_SMOOTHING * (latency - old)
            if versus is not None:
                self._record_comparison(arm_id, event.comparator_arm, reward, versus)
            record["reported"] = True
            self.state["updated_at"] = _utc()
            return {"updated": True, "arm_id": arm_id, "reward": reward}

    def _learn(self, item: Dict[str, Any], x: Sequence[float], reward: float) -> None:
        """A <- g*A + (1-g)*l0*I + x*x', b <- g*b + (1-g)*l0*theta0 + r*x."""
        g, strength, theta0 = self.config.discount, item["prior_strength"], item["theta0"]
        a, n = item["A"], range(len(x))
        item["A"] = [[g * a[i][j] + ((1.0 - g) * strength if i == j else 0.0) + x[i] * x[j] for j in n] for i in n]
        item["b"] = [g * item["b"][i] + (1.0 - g) * strength * theta0[i] + reward * x[i] for i in n]

    def _comparison(self, event: FeedbackEvent, record: Dict[str, Any]) -> Optional[float]:
        if event.comparator_arm is None and event.comparator_reward is None:
            return None
        if event.comparator_arm is None or event.comparator_reward is None:
            raise ValueError("comparator_arm and comparator_reward must be given together")
        other = next((arm for arm in self.config.arms if arm.arm_id == event.comparator_arm), None)
        if other is None or other.arm_id == record["arm_id"]:
            raise ValueError("comparator_arm must be another configured arm")
        if record["tainted"] and not other.local:
            raise TaintError("a confidential request cannot be compared with a non-local arm")
        return max(0.0, min(1.0, _finite(event.comparator_reward, "comparator_reward")))

    def _record_comparison(self, arm_id: str, other_id: str, reward: float, versus: float) -> None:
        g, wins = self.config.discount, self.state["bt_wins"]
        for row in wins.values():
            for loser in row:
                row[loser] *= g
        share = 1.0 if reward > versus else 0.0 if reward < versus else 0.5
        for winner, loser, amount in ((arm_id, other_id, share), (other_id, arm_id, 1.0 - share)):
            if amount:
                row = wins.setdefault(winner, {})
                row[loser] = row.get(loser, 0.0) + amount
        for name, skill in fit_skills(list(self.state["arms"]), wins, self.config.bt_ridge).items():
            self.state["arms"][name]["bt_skill"] = skill

    def refill(self, arm_id: Optional[str] = None) -> None:
        """Give one arm, or every arm, its full quota again."""
        with self._lock:
            if arm_id is not None and arm_id not in {arm.arm_id for arm in self.config.arms}:
                raise ValueError("unknown arm")
            for arm in self.config.arms:
                if arm_id in (None, arm.arm_id):
                    self.state["arms"][arm.arm_id]["quota_used"] = 0.0

    def status(self) -> Dict[str, Any]:
        with self._lock:
            arms = {}
            for arm in self.config.arms:
                item = self.state["arms"][arm.arm_id]
                arms[arm.arm_id] = {key: item[key] for key in (
                    "pulls", "successes", "failures", "last_reward", "breaker_until", "latency_ewma", "bt_skill")}
                arms[arm.arm_id].update(
                    local=arm.local, enabled=arm.enabled, quota_remaining=self._quota_remaining(arm),
                    theta=[round(value, 6) for value in self._solve(arm.arm_id)[1]])
            return {"schema_version": self.state["schema_version"], "arms": arms, "decisions": len(self.state["decisions"])}
