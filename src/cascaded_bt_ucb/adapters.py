"""Stdlib-only model adapter interfaces and test adapter."""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

from ._version import __version__


class ModelAdapter(Protocol):
    def complete(self, prompt: str, *, arm: str, timeout: float = 30.0) -> str: ...


@dataclass
class OpenAICompatibleAdapter:
    base_url: str
    model: str
    api_key: str = ""
    user_agent: str = "cascaded-bt-ucb-router/" + __version__

    def complete(self, prompt: str, *, arm: str, timeout: float = 30.0) -> str:
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False}
        headers = {"Content-Type": "application/json", "User-Agent": self.user_agent}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        url = self.base_url.rstrip("/") + "/chat/completions"
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])


class DeterministicMockAdapter:
    def __init__(self, responses: Optional[Dict[str, str]] = None, latency: Optional[Dict[str, float]] = None):
        self.responses = dict(responses or {})
        self.latency = dict(latency or {})
        self.calls: List[Dict[str, Any]] = []

    def complete(self, prompt: str, *, arm: str, timeout: float = 30.0) -> str:
        self.calls.append({"arm": arm, "prompt": prompt})
        delay = float(self.latency.get(arm, 0.0))
        if delay:
            time.sleep(min(delay, timeout))
        return self.responses.get(arm, f"{arm}: {prompt[:80]}")
