"""Public data types for the cascaded router."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional, Tuple


class ConfigError(ValueError):
    """Raised when a configuration value is missing, mistyped or out of range."""


def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _number(value: Any, name: str) -> float:
    if not is_finite_number(value):
        raise ConfigError(f"{name} must be a finite number")
    return float(value)


def _boolean(value: Any, name: str) -> bool:
    # bool("false") is True, which would turn a cloud arm into a "local" one.
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false")
    return value


def _reject_unknown(data: Any, cls: type, where: str) -> None:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where} must be a JSON object")
    unknown = sorted(set(data) - {item.name for item in fields(cls)})
    if unknown:
        raise ConfigError(f"{where} has unknown keys: {', '.join(map(str, unknown))}")


@dataclass(frozen=True)
class ArmConfig:
    """One routing target.

    ``local`` is the owner's declaration; it is not verified. An arm without a
    ``capability_prior`` starts at 0.5 on the first feature.
    """

    arm_id: str
    endpoint: str = ""
    local: bool = False
    capability_prior: Tuple[float, ...] = ()
    quota: Optional[float] = None
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["capability_prior"] = list(self.capability_prior)
        return value

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArmConfig":
        _reject_unknown(data, cls, "arm")
        arm_id = data.get("arm_id")
        if not isinstance(arm_id, str) or not arm_id:
            raise ConfigError("arm_id must be a non-empty string")
        prior = data.get("capability_prior", ())
        if not isinstance(prior, (list, tuple)):
            raise ConfigError("capability_prior must be a list of numbers")
        endpoint = data.get("endpoint", "")
        if not isinstance(endpoint, str):
            raise ConfigError("endpoint must be a string")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ConfigError("metadata must be a JSON object")
        return cls(
            arm_id=arm_id, endpoint=endpoint, local=_boolean(data.get("local", False), "local"),
            capability_prior=tuple(_number(v, "capability_prior") for v in prior),
            quota=None if data.get("quota") is None else _number(data["quota"], "quota"),
            enabled=_boolean(data.get("enabled", True), "enabled"), metadata=dict(metadata),
        )


@dataclass(frozen=True)
class RouteRequest:
    """A routing question. ``task_id`` and ``metadata`` are for the caller; the router ignores them."""

    prompt: str
    task_id: Optional[str] = None
    confidential: bool = False
    features: Tuple[float, ...] = ()
    preferred_arm: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteDecision:
    decision_id: str
    arm_id: str
    reason: str
    tainted: bool
    score: float
    feature_vector: Tuple[float, ...]
    created_at: str
    fallback: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["feature_vector"] = list(self.feature_vector)
        return value


@dataclass(frozen=True)
class FeedbackEvent:
    """Outcome of one decision.

    ``comparator_arm`` and ``comparator_reward`` describe a second arm that was
    given the same request; both are needed to record a paired comparison.
    """

    decision_id: str
    reward: float
    verified: bool = True
    comparator_arm: Optional[str] = None
    note: str = ""
    comparator_reward: Optional[float] = None
    latency_s: Optional[float] = None


@dataclass
class RouterConfig:
    arms: List[ArmConfig]
    prior_strength: float = 2.0
    discount: float = 0.99
    exploration: float = 0.2
    breaker_failure_limit: int = 3
    breaker_cooldown_s: float = 30.0
    state_path: Optional[str] = None
    taint_patterns: Tuple[str, ...] = ()
    context_dim: int = 10
    bt_weight: float = 0.1
    bt_ridge: float = 1.0
    max_decisions: int = 1000

    def local_arms(self) -> List[ArmConfig]:
        return [arm for arm in self.arms if arm.local and arm.enabled]

    def enabled_arms(self) -> List[ArmConfig]:
        return [arm for arm in self.arms if arm.enabled]

    def validate(self) -> None:
        """Raise ConfigError if any value is unusable."""
        if not self.arms:
            raise ConfigError("at least one arm is required")
        ids = [arm.arm_id for arm in self.arms]
        if len(set(ids)) != len(ids):
            raise ConfigError("arm_id values must be unique")
        for name in ("context_dim", "breaker_failure_limit", "max_decisions"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"{name} must be an integer")
        for name in ("prior_strength", "discount", "exploration", "breaker_cooldown_s", "bt_weight", "bt_ridge"):
            _number(getattr(self, name), name)
        if self.context_dim < 1 or self.max_decisions < 1:
            raise ConfigError("context_dim and max_decisions must be at least 1")
        if self.prior_strength <= 0 or self.bt_ridge <= 0:
            raise ConfigError("prior_strength and bt_ridge must be positive")
        if not 0 < self.discount <= 1:
            raise ConfigError("discount must be in (0, 1]")
        if min(self.exploration, self.breaker_cooldown_s, self.bt_weight, self.breaker_failure_limit) < 0:
            raise ConfigError("exploration, bt_weight and the breaker settings must not be negative")
        for pattern in self.taint_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ConfigError(f"taint_patterns has an invalid expression: {exc}") from exc
        for arm in self.arms:
            _boolean(arm.local, "local")
            _boolean(arm.enabled, "enabled")
            if arm.quota is not None and _number(arm.quota, "quota") < 0:
                raise ConfigError("quota must not be negative")
            if len(arm.capability_prior) > self.context_dim:
                raise ConfigError(f"capability_prior of {arm.arm_id} is longer than context_dim")
            for value in arm.capability_prior:
                _number(value, "capability_prior")

    def to_dict(self) -> Dict[str, Any]:
        value = {item.name: getattr(self, item.name) for item in fields(self)}
        value["arms"] = [arm.to_dict() for arm in self.arms]
        value["taint_patterns"] = list(self.taint_patterns)
        return value

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RouterConfig":
        _reject_unknown(data, cls, "configuration")
        arms = data.get("arms")
        if not isinstance(arms, list):
            raise ConfigError("arms must be a list")
        patterns = data.get("taint_patterns", [])
        if not isinstance(patterns, (list, tuple)) or not all(isinstance(p, str) for p in patterns):
            raise ConfigError("taint_patterns must be a list of strings")
        state_path = data.get("state_path")
        if state_path is not None and not isinstance(state_path, str):
            raise ConfigError("state_path must be a string")
        rest = {k: v for k, v in data.items() if k not in ("arms", "taint_patterns")}
        config = cls(arms=[ArmConfig.from_dict(arm) for arm in arms], taint_patterns=tuple(patterns), **rest)
        config.validate()
        return config

    @classmethod
    def from_file(cls, path: str) -> "RouterConfig":
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except OSError as exc:
            raise ConfigError(f"cannot read configuration {path}: {exc.strerror}") from exc
        except ValueError as exc:
            raise ConfigError(f"configuration {path} is not valid JSON") from exc
        return cls.from_dict(data)
