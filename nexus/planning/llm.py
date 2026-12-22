"""JSON chat completions for task parsing and skill planning."""
from copy import deepcopy
from http.client import HTTPException
import json
import os
from typing import Protocol
import urllib.request

from nexus.core.errors import PlanningError


class LLMClient(Protocol):
    def complete_json(self, messages: list[dict[str, str]]) -> dict: ...


class QwenClient:
    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not self.api_key:
            raise PlanningError("Set DASHSCOPE_API_KEY to use --instruction, or supply an offline --task.")
        self.model = model or os.environ.get("NEXUS_LLM_MODEL", "qwen-plus")
        self.base_url = base_url or os.environ.get(
            "NEXUS_LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    def complete_json(self, messages: list[dict[str, str]]) -> dict:
        payload = dict(model=self.model, messages=messages, temperature=0, enable_thinking=False,
                       response_format={"type": "json_object"})
        try:
            request = urllib.request.Request(
                self.base_url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode(),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
        except (OSError, HTTPException, ValueError) as exc:
            raise PlanningError(f"DashScope request failed for {self.model}: {exc}. "
                                "Check DASHSCOPE_API_KEY, NEXUS_LLM_BASE_URL and NEXUS_LLM_MODEL.") from exc
        try:
            content = json.loads(body)["choices"][0]["message"]["content"]
            result = json.loads(content)
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, IndexError, TypeError) as exc:
            raise PlanningError(f"Invalid DashScope JSON response for {self.model}: {exc}. "
                                "Check that the endpoint supports JSON chat completions.") from exc
        if not isinstance(result, dict):
            raise PlanningError(f"Expected a JSON object from {self.model}, got {type(result).__name__}")
        return result


class FakeLLM:
    """Play back one response per call, retaining a snapshot of each conversation."""

    def __init__(self, responses: list[dict]):
        self.responses = iter(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete_json(self, messages: list[dict[str, str]]) -> dict:
        self.calls.append(deepcopy(messages))
        return next(self.responses)
