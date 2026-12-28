"""The fixed language-model endpoint: OCI's LLMClient plus token accounting."""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Sequence

from synthetic_data.config import LLMConfig
from synthetic_data.llm_client import LLMClient

_THINK = re.compile(r"<think>.*?</think>", re.S)


class CountingClient(LLMClient):
    """LLMClient that records served-token usage and strips empty reasoning blocks."""

    def __init__(self, config: LLMConfig, usage: dict[str, int], lock: threading.Lock):
        super().__init__(config)
        self.usage, self.lock = usage, lock

    def _content(self, response: Any) -> str:
        with self.lock:
            self.usage["requests"] += 1
            self.usage["prompt_tokens"] += int(response.usage.prompt_tokens)
            self.usage["completion_tokens"] += int(response.usage.completion_tokens)
        return _THINK.sub("", super()._content(response) or "").strip()


class LanguageModel:
    """Chat requests with thinking off; one LLMClient per response schema."""

    def __init__(self, url: str, model: str, workers: int = 160, timeout: float = 600.0):
        self.url, self.model, self.workers, self.timeout = url, model, workers, timeout
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._lock = threading.Lock()
        self._clients: dict[str, CountingClient] = {}

    def _client(self, response_format: Mapping[str, Any] | None) -> CountingClient:
        key = json.dumps(response_format, sort_keys=True)
        with self._lock:
            if key not in self._clients:
                body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
                if response_format:
                    body["response_format"] = dict(response_format)
                self._clients[key] = CountingClient(
                    LLMConfig(api_base_url=self.url, model_name=self.model, timeout=self.timeout,
                              extra_body=body, reject_incomplete=True), self.usage, self._lock)
            return self._clients[key]

    def text(self, messages: Sequence[Mapping[str, str]], *, temperature: float, max_tokens: int,
             response_format: Mapping[str, Any] | None = None) -> str:
        """One completion; transport errors are retried, an incomplete reply raises ValueError."""

        system = messages[0]["content"] if messages[0]["role"] == "system" else None
        user = messages[-1]["content"]
        for attempt in range(4):
            try:
                return self._client(response_format).generate(
                    user, system_prompt=system, temperature=temperature, max_tokens=max_tokens)
            except ValueError:
                raise
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2.0 * 2**attempt)
        raise AssertionError("unreachable")

    def validated(self, messages: Sequence[Mapping[str, str]], validate: Callable[[Any], Any], *,
                  max_tokens: int, repairs: int, temperature: float = 0.0,
                  response_format: Mapping[str, Any] | None = None) -> tuple[Any, list[str]]:
        """Parse JSON and validate it, resending with the problem on failure.

        Returns (validated value or None, problems of every rejected reply).
        """

        messages, problems = list(messages), []
        user = messages[-1]["content"]
        for attempt in range(repairs + 1):
            reply = ""
            try:
                reply = self.text(messages, temperature=temperature if attempt == 0 else max(temperature, 0.3),
                                  max_tokens=max_tokens,
                                  response_format=response_format or {"type": "json_object"})
                return validate(LLMClient._parse_json(reply)), problems
            except ValueError as error:
                problems.append(str(error)[:1500])
                messages[-1] = {"role": "user", "content": (
                    f"{user}\n\nA previous reply was rejected.\nPrevious reply:\n{reply[:6000]}\n\n"
                    f"Problems: {problems[-1]}\n\nReturn a corrected JSON object.")}
        return None, problems

    def map(self, function: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        if not items:
            return []
        with ThreadPoolExecutor(min(self.workers, len(items))) as pool:
            return list(pool.map(function, items))
