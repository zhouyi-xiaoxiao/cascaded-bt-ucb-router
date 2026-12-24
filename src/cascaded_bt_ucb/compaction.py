"""Portable, prefix-preserving context compaction helpers."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class CompactionResult:
    messages: List[Dict[str, Any]]
    estimated_tokens: int
    compacted: bool
    preserved_prefix: int
    summary: str = ""


class ContextCompactor:
    def __init__(self, context_limit: int = 131072, trigger_ratio: float = 0.70,
                 retained_steps: int = 4, retained_ratio: float = 0.18):
        if context_limit <= 0 or not 0 < trigger_ratio < 1:
            raise ValueError("context_limit and trigger_ratio are invalid")
        self.context_limit = int(context_limit)
        self.trigger_ratio = float(trigger_ratio)
        self.retained_steps = max(1, int(retained_steps))
        self.retained_ratio = float(retained_ratio)

    @staticmethod
    def estimate_tokens(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, (dict, list, tuple)):
            if isinstance(value, dict):
                return sum(ContextCompactor.estimate_tokens(k) + ContextCompactor.estimate_tokens(v) for k, v in value.items())
            return sum(ContextCompactor.estimate_tokens(item) for item in value)
        text = str(value)
        if not text:
            return 0
        cjk = sum(1 for ch in text if "\u2e80" <= ch <= "\u9fff")
        non_cjk = len(text) - cjk
        return max(1, int(cjk * 1.15 + non_cjk / 3.8))

    def should_compact(self, messages: Sequence[Dict[str, Any]]) -> bool:
        return self.estimate_tokens(messages) >= int(self.context_limit * self.trigger_ratio)

    @staticmethod
    def _steps(messages: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        steps: List[List[Dict[str, Any]]] = []
        for message in messages:
            role = message.get("role")
            if role == "user":
                steps.append([message])
            elif steps:
                steps[-1].append(message)
            else:
                steps.append([message])
        return steps

    @staticmethod
    def _valid_summary(summary: str) -> bool:
        value = str(summary or "").strip()
        if not value or len(value) < 12:
            return False
        if "<tool_call>" in value or "```" in value and value.count("```") % 2:
            return False
        return True

    def build_summary_request(self, older: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        text = "\n".join(f"{m.get('role', 'unknown')}: {m.get('content', '')}" for m in older)
        return {
            "messages": [
                {"role": "system", "content": "Summarize facts, decisions, constraints, and unresolved work. Preserve identifiers exactly."},
                {"role": "user", "content": text},
            ],
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 2400,
            "tool_choice": "none",
            "thinking_budget_tokens": 0,
        }

    def compact(self, messages: Sequence[Dict[str, Any]], summary: Optional[str] = None) -> CompactionResult:
        original = [dict(m) for m in messages]
        total = self.estimate_tokens(original)
        if total < int(self.context_limit * self.trigger_ratio):
            return CompactionResult(original, total, False, len(original))
        steps = self._steps(original)
        if len(steps) <= self.retained_steps:
            return CompactionResult(original, total, False, len(original))
        if summary is None or not self._valid_summary(summary):
            return CompactionResult(original, total, False, len(original))
        first = len(steps) - self.retained_steps
        budget = self.retained_ratio * self.context_limit
        while first < len(steps) - 1 and self.estimate_tokens(steps[first:]) > budget:
            first += 1
        prefix = [m for step in steps[:first] for m in step if m.get("role") == "system"]
        compacted = prefix + [{"role": "system", "content": "[Context summary]\n" + summary}]
        compacted.extend(m for step in steps[first:] for m in step)
        size = self.estimate_tokens(compacted)
        if size >= total:
            return CompactionResult(original, total, False, len(original))
        return CompactionResult(compacted, size, True, len(prefix), summary)

    def rollback(self, result: CompactionResult, original: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not result.compacted or not self._valid_summary(result.summary):
            return [dict(m) for m in original]
        if result.estimated_tokens >= self.estimate_tokens(original):
            return [dict(m) for m in original]
        return [dict(m) for m in result.messages]
