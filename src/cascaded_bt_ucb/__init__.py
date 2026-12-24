"""Request router that keeps confidential prompts on local arms and learns from verified outcomes."""
from ._version import __version__
from .adapters import DeterministicMockAdapter, ModelAdapter, OpenAICompatibleAdapter
from .bandit import CascadedBTUCBRouter, NoAvailableArmError
from .bradley_terry import fit_skills
from .compaction import ContextCompactor
from .state import StateError
from .taint import TaintError, TaintPolicy, TaintScanner
from .types import ArmConfig, ConfigError, FeedbackEvent, RouteDecision, RouteRequest, RouterConfig

__all__ = [
    "ArmConfig", "CascadedBTUCBRouter", "ConfigError", "ContextCompactor", "DeterministicMockAdapter", "FeedbackEvent",
    "ModelAdapter", "NoAvailableArmError", "OpenAICompatibleAdapter", "RouteDecision", "RouteRequest", "RouterConfig",
    "StateError", "TaintError", "TaintPolicy", "TaintScanner", "__version__", "fit_skills",
]
