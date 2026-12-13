"""Public data types for the cascaded router."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ArmConfig:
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
        return cls(
            arm_id=str(data["arm_id"]), endpoint=str(data.get("endpoint", "")),
            local=bool(data.get("local", False)),
            capability_prior=tuple(float(v) for v in data.get("capability_prior", ())),
            quota=None if data.get("quota") is None else float(data["quota"]),
            enabled=bool(data.get("enabled", True)), metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class RouteRequest:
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
    decision_id: str
    reward: float
    verified: bool = True
    comparator_arm: Optional[str] = None
    note: str = ""


@dataclass
class RouterConfig:
    arms: List[ArmConfig]
    prior_strength: float = 2.0
    discount: float = 0.97
    exploration: float = 1.25
    breaker_failure_limit: int = 3
    breaker_cooldown_s: float = 30.0
    state_path: Optional[str] = None
    taint_patterns: Tuple[str, ...] = ()
    context_dim: int = 10

    def local_arms(self) -> List[ArmConfig]:
        return [arm for arm in self.arms if arm.local and arm.enabled]

    def enabled_arms(self) -> List[ArmConfig]:
        return [arm for arm in self.arms if arm.enabled]
