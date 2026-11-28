# synthetic_data/llm_client.py
"""OpenAI-compatible LLM client wrapper."""

import logging
import json
import re
import threading
from typing import Optional, Dict, Any, Tuple, Type, Union

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - exercised only when optional dependency is absent
    OpenAI = None

from .config import LLMConfig


logger = logging.getLogger(__name__)

_NEMOTRON_3_5_RE = re.compile(r"nemotron[-_ ]?3[._]5(?![0-9])", re.IGNORECASE)
_REASONING_BLOCK_RE = re.compile(
    r"(?:<(?:think|reasoning)>.*?</(?:think|reasoning)>|<\|channel>thought.*?<channel\|>)\s*",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)
_DOCUMENT_JSON_KEYS = (
    "document",
    "clinical_document",
    "note",
    "clinical_note",
    "note_text",
    "text",
    "content",
    "report",
    "narrative",
)


def strip_reasoning_blocks(text: str) -> str:
    """Remove leading/inline closed reasoning blocks when non-empty answer text remains."""
    if not isinstance(text, str) or not text:
        return text
    cleaned = _REASONING_BLOCK_RE.sub("", text).strip()
    return cleaned if cleaned else text.strip()


def parse_json_response(
    text: str,
    *,
    expect_type: Optional[Union[Type[Any], Tuple[Type[Any], ...]]] = None,
) -> Any:
    """Parse a JSON object or array from an LLM response robustly.

    Handles reasoning blocks (``<think>...</think>``), Markdown code fences,
    leading/trailing commentary, and nested JSON structures via
    ``json.JSONDecoder.raw_decode`` instead of fragile regexes.
    """
    if not isinstance(text, str):
        raise ValueError(f"Expected string LLM response for JSON parsing, got {type(text).__name__}")
    cleaned = strip_reasoning_blocks(text).strip()
    if not cleaned:
        raise ValueError("Empty LLM response; could not parse JSON")

    def _matches(val: Any) -> bool:
        return expect_type is None or isinstance(val, expect_type)

    candidates = [cleaned]
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        fenced = fence_match.group(1).strip()
        if fenced and fenced != cleaned:
            candidates.append(fenced)

    for cand in candidates:
        try:
            direct = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if _matches(direct):
            return direct

    # Scan with JSONDecoder to handle prose prefixes, inline braces, and nested structures.
    decoder = json.JSONDecoder()
    allow_obj = expect_type is None or (
        isinstance(expect_type, tuple) and dict in expect_type
    ) or expect_type is dict
    allow_arr = expect_type is None or (
        isinstance(expect_type, tuple) and list in expect_type
    ) or expect_type is list
    openers = set()
    if allow_obj:
        openers.add("{")
    if allow_arr:
        openers.add("[")
    if not openers:
        openers = {"{", "["}

    decoded: list[tuple[int, int, Any]] = []
    for start, ch in enumerate(cleaned):
        if ch not in openers:
            continue
        try:
            val, consumed = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue
        if _matches(val):
            decoded.append((start + consumed, start, val))

    if decoded:
        # Prefer the value ending latest; break ties in favor of the outermost (earliest-starting) one.
        _end, _start, val = max(decoded, key=lambda item: (item[0], -item[1]))
        return val

    raise ValueError(f"Could not parse JSON from LLM response: {cleaned[:500]}...")


def unwrap_plain_text_document(text: str) -> str:
    """Unwrap accidental Markdown fences or single-document JSON wrappers around prose.

    Leaves genuine multi-field structured JSON payloads untouched so downstream
    validators (e.g. ``_clinical_document``) still catch non-prose dumps loudly.
    """
    if not isinstance(text, str):
        return text
    cleaned = strip_reasoning_blocks(text).strip()
    if not cleaned:
        return cleaned

    # Unwrap a single outer Markdown code fence (e.g. ```markdown ... ``` or ```text ... ```)
    fence = _FENCED_BLOCK_RE.match(cleaned)
    if fence:
        inner = fence.group(1).strip()
        if inner:
            cleaned = inner

    # Unwrap an accidental JSON document wrapper (e.g. {"note": "..."} or {"document": "..."})
    if cleaned.startswith(("{", "[")):
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return cleaned
        if isinstance(parsed, dict):
            # Named clinical-document wrapper key when dict only holds one text body (+ optional simple metadata)
            for key in _DOCUMENT_JSON_KEYS:
                val = parsed.get(key)
                if isinstance(val, str) and val.strip() and len(parsed) <= 2:
                    other_vals = [v for k, v in parsed.items() if k != key]
                    if all(isinstance(v, (str, int, float, type(None))) for v in other_vals):
                        return val.strip()
            # Single-key dict holding a prose string (not a short scalar/code)
            if len(parsed) == 1:
                only_val = next(iter(parsed.values()))
                if isinstance(only_val, str) and len(only_val.strip()) >= 20:
                    return only_val.strip()
        elif isinstance(parsed, list) and parsed and all(isinstance(x, str) and x.strip() for x in parsed):
            # Do not collapse tagged event timelines like ["<demographics> ...", ...]
            if not any(re.match(r"^\s*<\w+>", x) for x in parsed):
                return "\n\n".join(x.strip() for x in parsed)

    return cleaned


def is_nemotron_3_5(model_name: Optional[str]) -> bool:
    """True for NVIDIA Nemotron 3.5 Super models (which require temp=1.0, top_p=0.95)."""
    return bool(model_name and _NEMOTRON_3_5_RE.search(str(model_name)))


def nemotron_3_5_extra_body(*, enable_thinking: bool = False) -> Dict[str, Any]:
    """NVIDIA recommended sampling profile for Nemotron 3.5."""
    return {
        "top_p": 0.95,
        "top_k": 0,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }


class LLMClient:
    """Client for OpenAI-compatible LLM APIs (works with vLLM, local models, etc.)."""
    
    def __init__(self, config: LLMConfig):
        """
        Initialize the LLM client.
        
        Args:
            config: LLM configuration with API URL, key, model name, etc.
        """
        if OpenAI is None:
            raise ImportError(
                "The 'openai' package is required for API-server synthetic data "
                "generation. Install it with: pip install openai"
            )
        self.config = config
        self.client = OpenAI(
            base_url=config.api_base_url,
            api_key=config.api_key if config.api_key else "dummy-key",  # Some servers require non-empty
            timeout=config.timeout,
        )
        self._clients = [self.client]
        if config.api_base_urls:
            self.client.close()
            self._clients = [
                OpenAI(base_url=url, api_key=config.api_key or "dummy-key", timeout=config.timeout)
                for url in config.api_base_urls
            ]
            self.client = self._clients[0]
        self._dispatch_lock = threading.Lock()
        self._next_replica = 0
        logger.info(f"LLM client initialized with base_url={config.api_base_url}, model={config.model_name}")

    def _replica(self):
        with self._dispatch_lock:
            client = self._clients[self._next_replica % len(self._clients)]
            self._next_replica += 1
            return client

    def close(self):
        for client in self._clients:
            client.close()

    def _content(self, response):
        choice = response.choices[0]
        raw = choice.message.content
        if self.config.reject_incomplete:
            if choice.finish_reason != "stop" or not (raw or "").strip():
                raise ValueError(f"Incomplete generation: finish_reason={choice.finish_reason!r}")
        if isinstance(raw, str):
            return strip_reasoning_blocks(raw)
        return raw
    
    def _request_sampling_kwargs(
        self, temperature: Optional[float], max_tokens: Optional[int]
    ) -> Dict[str, Any]:
        """Build sampling arguments, applying NVIDIA's recommended profile for Nemotron 3.5."""
        if is_nemotron_3_5(self.config.model_name):
            eff_temp = 1.0
            extra = {**nemotron_3_5_extra_body(enable_thinking=False), **(self.config.extra_body or {})}
        else:
            eff_temp = temperature if temperature is not None else self.config.temperature
            extra = dict(self.config.extra_body) if self.config.extra_body else {}
        kwargs: Dict[str, Any] = {
            "temperature": eff_temp,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }
        if extra:
            kwargs["extra_body"] = extra
        return kwargs

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Override config temperature
            max_tokens: Override config max_tokens
            
        Returns:
            Generated text response
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self._replica().chat.completions.create(
            model=self.config.model_name,
            messages=messages,
            **self._request_sampling_kwargs(temperature, max_tokens),
        )
        return self._content(response)
    
    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        """
        Generate a JSON response from the LLM, retrying on failure.

        Attempts to use JSON mode if supported, falls back to parsing.
        Retries up to max_retries times on parse failures.

        Args:
            prompt: User prompt (should request JSON output)
            system_prompt: Optional system prompt
            temperature: Override config temperature
            max_tokens: Override config max_tokens
            max_retries: Number of attempts before raising (default: 3)

        Returns:
            Parsed JSON as dictionary
        """
        # Add JSON instruction to prompt if not present
        if "json" not in prompt.lower():
            prompt = prompt + "\n\nRespond with valid JSON only."

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        last_error = None
        for attempt in range(1, max_retries + 1):
            client = self._replica()
            try:
                sampling = self._request_sampling_kwargs(temperature, max_tokens)
                try:
                    # Try with JSON response format (OpenAI compatible)
                    response = client.chat.completions.create(
                        model=self.config.model_name,
                        messages=messages,
                        response_format={"type": "json_object"},
                        **sampling,
                    )
                except Exception as e:
                    # Fall back to regular generation if JSON mode not supported
                    logger.debug(f"JSON mode not supported, falling back to regular generation: {e}")
                    response = client.chat.completions.create(
                        model=self.config.model_name,
                        messages=messages,
                        **sampling,
                    )

                # Parse JSON from response
                text = self._content(response)
                return self._parse_json(text)
            except (ValueError, json.JSONDecodeError) as e:
                last_error = e
                if attempt < max_retries:
                    logger.warning(
                        f"JSON parse failed (attempt {attempt}/{max_retries}): {e}. Retrying..."
                    )
                else:
                    logger.error(
                        f"JSON parse failed after {max_retries} attempts: {e}"
                    )
        raise last_error
    
    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        """Parse a JSON object from an LLM response, handling fences, reasoning, and commentary."""
        return parse_json_response(text, expect_type=dict)
