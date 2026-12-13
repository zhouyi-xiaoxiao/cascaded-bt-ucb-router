"""Cascaded BT-UCB router."""
from .adapters import DeterministicMockAdapter, ModelAdapter, OpenAICompatibleAdapter
from .bandit import CascadedBTUCBRouter
from .compaction import ContextCompactor
from .taint import TaintError, TaintPolicy, TaintScanner
from .types import ArmConfig, FeedbackEvent, RouteDecision, RouteRequest, RouterConfig

__version__ = "0.1.0"
__all__ = ["ArmConfig", "FeedbackEvent", "RouteDecision", "RouteRequest", "RouterConfig", "CascadedBTUCBRouter", "ContextCompactor", "TaintError", "TaintPolicy", "TaintScanner", "DeterministicMockAdapter", "OpenAICompatibleAdapter", "ModelAdapter"]
