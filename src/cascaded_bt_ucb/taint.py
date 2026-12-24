"""Fail-closed local data residency and confidential payload protection."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

from .types import ArmConfig


@dataclass(frozen=True)
class TaintPolicy:
    """Scanner settings.

    ``fail_closed`` only affects ``TaintScanner.choose_arm``. The router always
    fails closed, whatever this is set to.
    """

    local_arm_ids: Sequence[str]
    custom_patterns: Sequence[str] = ()
    fail_closed: bool = True
    allow_email: bool = False


@dataclass(frozen=True)
class TaintFinding:
    kind: str
    excerpt: str


@dataclass(frozen=True)
class TaintResult:
    tainted: bool
    findings: List[TaintFinding] = field(default_factory=list)


class TaintError(RuntimeError):
    """Raised when a tainted request has no eligible local destination."""


class TaintScanner:
    """Monotonic scanner for secrets, private paths, PII and custom rules."""

    DEFAULT_PATTERNS = (
        ("private-key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", re.I)),
        ("api-token", re.compile(r"\b(?:sk|rk|pk|ghp|glpat|xox[baprs])[-_][A-Za-z0-9_-]{12,}\b", re.I)),
        ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.I)),
        ("cloud-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
        ("email", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
        ("phone", re.compile(r"(?<!\d)(?:\+?\d[\d .()-]{8,}\d)(?!\d)")),
        ("credit-card", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")),
        ("private-path", re.compile(r"(?:^|[\s\"'])/(?:Users|home|private|var)/[^\s\"']+")),
        ("secret-label", re.compile(r"\b(?:password|passwd|secret|private[_ -]?key|access[_ -]?token)\s*[:=]", re.I)),
        ("confidential-label", re.compile(r"\b(?:confidential|restricted|protected health|personal data|private repository)\b", re.I)),
    )

    def __init__(self, policy: TaintPolicy):
        self.policy = policy
        compiled = list(self.DEFAULT_PATTERNS)
        for index, pattern in enumerate(policy.custom_patterns):
            compiled.append((f"custom-{index}", re.compile(pattern, re.I)))
        self._patterns = compiled

    def scan(self, text: str) -> TaintResult:
        findings: List[TaintFinding] = []
        value = str(text or "")
        for kind, pattern in self._patterns:
            if kind == "email" and self.policy.allow_email:
                continue
            match = pattern.search(value)
            if match:
                excerpt = match.group(0)
                if len(excerpt) > 48:
                    excerpt = excerpt[:20] + "…" + excerpt[-20:]
                findings.append(TaintFinding(kind, excerpt))
        return TaintResult(bool(findings), findings)

    def local_arms(self, arms: Iterable[ArmConfig]) -> List[ArmConfig]:
        """The enabled arms that a tainted request may use."""
        local_ids = set(self.policy.local_arm_ids)
        return [arm for arm in arms if arm.enabled and arm.local and arm.arm_id in local_ids]

    def choose_arm(self, result: TaintResult, arms: Iterable[ArmConfig]) -> Optional[ArmConfig]:
        if not result.tainted:
            return None
        local = self.local_arms(arms)
        if not local and self.policy.fail_closed:
            raise TaintError("tainted request has no eligible local arm")
        return local[0] if local else None

    def route(self, text: str, arms: Iterable[ArmConfig]) -> Optional[ArmConfig]:
        return self.choose_arm(self.scan(text), arms)
