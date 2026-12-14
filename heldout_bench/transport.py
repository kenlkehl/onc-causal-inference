"""Chat clients with a request cache (independent of ``oci``).

Every request is keyed by the SHA-256 of its canonical JSON (model, messages,
sampling settings, seed, and any extra request fields). A cached response is
returned without contacting the server, so a rerun over the same plans is
byte-identical and an interrupted render resumes where it stopped. The
generator is not tied to one writer model; ``writer_guard.py`` decides which
model families may write.

* ``OpenAIChatClient``: any OpenAI-compatible server (``/chat/completions``),
  for example vLLM or SGLang serving an open-weights model. ``extra_body``
  adds server-specific request fields (for example
  ``{"chat_template_kwargs": {"enable_thinking": false}}`` or ``top_k``); they
  are part of the cache key and recorded in the corpus manifest.
  ``skip_reasoning`` ends every request with an empty assistant message that
  the server continues (``continue_final_message``), so a reasoning model whose
  chat template opens the model's turn at its visible answer writes no hidden
  reasoning. The writer check probes this once (a reasoning reply refuses the
  writer); afterwards a reply whose model opened a reasoning block after its
  visible answer had begun, which the server returns apart from the answer,
  keeps the visible answer for QC, drops the reasoning, and is counted
  (``Completion.reasoning_dropped``). Reasoning inside a visible answer
  rejects that response before caching. The renderer can restart the note.
  ``/models``
  lists each served name with its ``root`` (the weights it aliases), and both
  reach the writer guard; every response's ``model`` must be the checked name
  or its root (or another name of the same family class, never a denied one).
* ``DatabricksGatewayClient``: a Claude endpoint of the Databricks Unity AI
  Gateway (Anthropic Messages API at ``{host}/ai-gateway/anthropic``), with
  bearer tokens from the Databricks CLI login (``databricks auth token``).
  Claude 5.5 models reject ``temperature`` and ``top_p`` and take no seed, so
  the request body carries only the messages, ``max_tokens``, and the effort;
  the seed stays in the cache key so that distinct attempts stay distinct.
* ``FakeChatClient``: deterministic tests and dry runs.
"""

from __future__ import annotations

import configparser
import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Protocol
import urllib.error
import urllib.request

from heldout_bench.writer_guard import WriterRefused, classify

THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)
THINK_END = re.compile(r"</think>", re.IGNORECASE)
CHANNEL = re.compile(r"<\|channel\|>(\w+).*?<\|message\|>", re.DOTALL | re.IGNORECASE)
REASONING_TAG = re.compile(r"</?think>|<\|(?:channel|content_thinking)\|>", re.IGNORECASE)
#: Request fields ``OpenAIChatClient(skip_reasoning=True)`` adds (vLLM's chat-template controls).
SKIP_REASONING_FIELDS = {"add_generation_prompt": False, "continue_final_message": True}


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    #: The server returned a reasoning block apart from the visible answer, which was dropped (skip-reasoning).
    reasoning_dropped: bool = False


class ReasoningRejected(WriterRefused):
    """One unusable response from an already verified writer. Keep only usage."""

    def __init__(self, finish_reason: str, prompt_tokens: int, completion_tokens: int):
        super().__init__("Discarded a response containing reasoning with --skip-reasoning enabled")
        self.usage = Completion("", finish_reason, prompt_tokens, completion_tokens, cached=False)


class ChatClient(Protocol):
    model: str

    def complete(self, messages: list[dict[str, str]], *, seed: int, temperature: float, top_p: float,
                 max_tokens: int) -> Completion: ...

    def served_models(self) -> list[str]: ...


def canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def request_key(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(payload)).hexdigest()


def clean_text(text: str) -> str:
    """Return only visible text, including when the prompt opened the reasoning tag."""
    text = text or ""
    if "<|channel|>" in text.lower():
        # Discard analysis, tool calls, and incomplete channels, including truncated payloads.
        parts = []
        for channel in CHANNEL.finditer(text):
            if channel[1].lower() == "final":
                parts.append(re.split(r"<\|(?:end|return|start|channel)\|>", text[channel.end():], maxsplit=1, flags=re.IGNORECASE)[0])
        text = "\n".join(parts)
    text = THINK.sub("", text)
    return THINK_END.split(text)[-1].strip()


class RequestCache:
    def __init__(self, root: str | Path | None):
        self.root = Path(root) if root is not None else None

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if self.root is None:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, record: dict[str, Any]) -> None:
        if self.root is None:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, sort_keys=True)
        os.replace(tmp, path)


def _payload(model: str, messages: list[dict[str, str]], seed: int, temperature: float, top_p: float,
             max_tokens: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {"model": model, "messages": messages, "seed": int(seed), "temperature": float(temperature),
               "top_p": float(top_p), "max_tokens": int(max_tokens)}
    for key, value in (extra or {}).items():
        if key in payload:
            raise ValueError(f"extra request field {key!r} would replace a field the generator sets")
        payload[key] = value
    return payload


@dataclass
class OpenAIChatClient:
    base_url: str
    model: str
    api_key: str | None = None
    cache_dir: str | Path | None = None
    timeout: float = 600.0
    retries: int = 6
    #: Server-specific request fields merged into every request body (and its cache key).
    extra_body: dict[str, Any] | None = None
    #: Open the model's answer directly instead of letting it reason first: every request ends with an
    #: empty assistant message and asks the server to continue it (``continue_final_message``), so a
    #: chat template that starts the model's turn with its visible-answer marker leaves no room for a
    #: reasoning segment. Part of the cache key and the corpus manifest.
    skip_reasoning: bool = False
    _cache: RequestCache = field(init=False, repr=False)
    _roots: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self._cache = RequestCache(self.cache_dir)
        self.extra_body = copy.deepcopy(self.extra_body)
        if self.skip_reasoning and set(SKIP_REASONING_FIELDS) & set(self.extra_body or {}):
            raise ValueError(f"--skip-reasoning sets {sorted(SKIP_REASONING_FIELDS)}; leave them out of the extra fields")
        _payload(self.model, [], 0, 0.0, 1.0, 1, self._extra())  # reject conflicting extra fields early

    def _extra(self) -> dict[str, Any]:
        return {**(self.extra_body or {}), **(SKIP_REASONING_FIELDS if self.skip_reasoning else {})}

    def _messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if not self.skip_reasoning:
            return messages
        if not messages or messages[-1].get("role") == "assistant":
            raise ValueError("--skip-reasoning requires a nonempty conversation ending before the assistant turn")
        return [*messages, {"role": "assistant", "content": ""}]

    def describe(self) -> dict[str, Any]:
        out = {"transport": "openai_chat_completions", "extra_body": copy.deepcopy(self.extra_body or {}),
               "sampling": "temperature, top_p, seed, and max_tokens sent with every request"}
        if self.skip_reasoning:
            out["skip_reasoning"] = True
        return out

    def _request(self, method: str, path: str, body: bytes | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(f"{self.base_url}{path}", data=body, headers=headers, method=method)
        delay = 2.0
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise
                if attempt == self.retries:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")

    def served_models(self) -> list[str]:
        """Every model ID and ``root`` (the weights a served name aliases) the server lists."""

        data = self._request("GET", "/models")
        out: list[str] = []
        self._roots = {}
        for item in data.get("data", []):
            model_id = str(item["id"])
            root = str(item.get("root") or model_id)
            self._roots[model_id] = root
            out += [name for name in (model_id, root) if name not in out]
        return out

    def served_root(self) -> str | None:
        """The ``root`` the server listed for the requested model (after ``served_models``)."""

        return self._roots.get(self.model)

    def _check_response_model(self, served: str) -> None:
        """The model a response reports must be the checked writer, never another or a denied family."""

        if not served or served in (self.model, self.served_root()):
            return
        if classify(served) == "denied" or classify(served) != classify(self.model):
            raise WriterRefused(f"the server answered with model {served!r}, not the checked writer {self.model!r}")

    def complete(self, messages: list[dict[str, str]], *, seed: int, temperature: float, top_p: float,
                 max_tokens: int) -> Completion:
        payload = _payload(self.model, self._messages(messages), seed, temperature, top_p, max_tokens,
                           self._extra())
        key = request_key(payload)
        cached = self._cache.get(key)
        if cached is not None:
            self._check_response_model(str(cached.get("served_model") or ""))
            text = cached.get("text") or ""
            visible = clean_text(text)
            if visible and not (self.skip_reasoning and REASONING_TAG.search(text)):
                return Completion(visible, cached["finish_reason"], cached["prompt_tokens"],
                                  cached["completion_tokens"], True, bool(cached.get("reasoning_dropped")))
        record = self._generate(payload)
        self._cache.put(key, record)
        return Completion(record["text"], record["finish_reason"], record["prompt_tokens"],
                          record["completion_tokens"], False, bool(record.get("reasoning_dropped")))

    def probe_skip_reasoning(self) -> None:
        """Check the actual template and response format without using the patient cache."""
        messages = self._messages([{"role": "user", "content": PROBE_PROMPT}])
        self._generate(_payload(self.model, messages, 0, 0.0, 1.0, 16, self._extra()), strict=True)

    def _generate(self, payload: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
        """Probe failures refuse the writer. A tagged note reply is rejected in full."""
        data = self._request("POST", "/chat/completions", canonical(payload))
        self._check_response_model(str(data.get("model") or ""))
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        message = choice["message"]
        content = message.get("content") or ""
        separate = bool(message.get("reasoning_content") or message.get("reasoning"))
        tagged = bool(REASONING_TAG.search(content))
        if self.skip_reasoning and strict and (tagged or separate):
            raise WriterRefused("The writer returned reasoning with --skip-reasoning enabled")
        if self.skip_reasoning and (tagged or (separate and not content.strip())):
            raise ReasoningRejected(str(choice.get("finish_reason") or ""),
                                    int(usage.get("prompt_tokens") or 0),
                                    int(usage.get("completion_tokens") or 0))
        visible = clean_text(content)
        if strict and (not visible or choice.get("finish_reason") == "length" or visible.startswith("<")):
            raise WriterRefused("The writer probe returned no complete visible answer")
        if not visible:
            raise RuntimeError("The writer returned no visible answer. Check the template and token limit.")
        record = {
            "text": visible,
            "finish_reason": str(choice.get("finish_reason") or ""),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "served_model": str(data.get("model") or ""),
        }
        if separate or tagged:
            record["reasoning_dropped"] = True
        return record


GATEWAY_MESSAGES_PATH = "/ai-gateway/anthropic/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
STOP_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal"}
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
PROBE_PROMPT = "Reply with the single word OK."
USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


class GatewayError(RuntimeError):
    """A gateway request failed (the message never contains a credential)."""


def databricks_host(profile: str, config_file: str | Path | None = None) -> str:
    """The workspace URL of a Databricks CLI profile (``~/.databrickscfg``)."""

    path = Path(config_file or os.environ.get("DATABRICKS_CONFIG_FILE") or Path.home() / ".databrickscfg")
    parser = configparser.ConfigParser()
    parser.read(path)
    if not parser.has_option(profile, "host"):
        raise GatewayError(f"profile {profile!r} has no host in {path}; run "
                           f"`databricks auth login --host WORKSPACE_URL --profile {profile}`")
    return parser.get(profile, "host").rstrip("/")


class DatabricksCLITokens:
    """Bearer tokens from ``databricks auth token --profile P``, refreshed before they expire.

    The CLI refreshes the OAuth login itself; tokens are kept in memory only
    and never written to a log, cache, or error message.
    """

    def __init__(self, profile: str, cli: str | None = None, margin_seconds: float = 300.0):
        self.profile = profile
        self.cli = cli or os.environ.get("DATABRICKS_CLI", "databricks")
        self.margin = float(margin_seconds)
        self._token: str | None = None
        self._expires = 0.0
        self._lock = threading.Lock()

    def token(self, *, force: bool = False) -> str:
        with self._lock:
            if force or self._token is None or time.monotonic() > self._expires - self.margin:
                try:
                    out = subprocess.run([self.cli, "auth", "token", "--profile", self.profile],
                                         capture_output=True, text=True, timeout=120)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise GatewayError(f"could not run `{self.cli} auth token`: {type(exc).__name__}") from None
                if out.returncode != 0:
                    raise GatewayError(f"`databricks auth token --profile {self.profile}` failed "
                                       f"({out.stderr.strip()[:300]}); run `databricks auth login "
                                       f"--host WORKSPACE_URL --profile {self.profile}`")
                try:
                    data = json.loads(out.stdout)
                    self._token = str(data["access_token"])
                except (ValueError, KeyError):
                    raise GatewayError("`databricks auth token` did not return an access token") from None
                self._expires = time.monotonic() + float(data.get("expires_in") or 600)
            return self._token


@dataclass
class DatabricksGatewayClient:
    """A Claude endpoint of the Databricks Unity AI Gateway (Anthropic Messages API).

    ``model`` is the full gateway endpoint name
    (``ai_gateway_model_services_prod.<schema>.<endpoint>``). The gateway's
    model list is empty, so ``served_models`` sends one uncached probe and
    reports the model ID the endpoint answers with; every later response must
    report the same ID.
    """

    model: str
    profile: str = "unity-gateway"
    host: str | None = None
    effort: str | None = "low"
    cache_dir: str | Path | None = None
    timeout: float = 600.0
    retries: int = 8
    tokens: Any = None
    post: Callable[[str, dict[str, str], bytes], dict[str, Any]] | None = None
    gateway: bool = field(init=False, default=True)
    _cache: RequestCache = field(init=False, repr=False)
    _served: str | None = field(init=False, default=None, repr=False)
    _lock: threading.Lock = field(init=False, repr=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.host = (self.host or databricks_host(self.profile)).rstrip("/")
        self._cache = RequestCache(self.cache_dir)
        if self.tokens is None:
            self.tokens = DatabricksCLITokens(self.profile)

    def describe(self) -> dict[str, Any]:
        return {"transport": "databricks_ai_gateway_anthropic_messages", "effort": self.effort,
                "sampling": "provider default (temperature, top_p, and seed are not sent)"}

    def body(self, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body: dict[str, Any] = {
            "model": self.model, "max_tokens": int(max_tokens),
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"],
        }
        if system:
            body["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        return body

    def _send(self, url: str, headers: dict[str, str], data: bytes) -> dict[str, Any]:
        if self.post is not None:
            return self.post(url, headers, data)
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _request(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.host}{GATEWAY_MESSAGES_PATH}"
        data = canonical(body)
        delay, attempt, refreshed = 2.0, 0, False
        while True:
            headers = {"Authorization": f"Bearer {self.tokens.token()}", "Content-Type": "application/json",
                       "anthropic-version": ANTHROPIC_VERSION}
            try:
                return self._send(url, headers, data)
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:400].decode("utf-8", "replace") if exc.fp is not None else ""
                if exc.code in (401, 403) and not refreshed:
                    refreshed = True
                    self.tokens.token(force=True)
                    continue
                if exc.code not in RETRY_STATUS or attempt >= self.retries:
                    raise GatewayError(f"HTTP {exc.code} from the gateway: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt >= self.retries:
                    raise GatewayError(f"gateway unreachable: {type(exc).__name__}: {exc}") from None
            attempt += 1
            time.sleep(delay * (0.5 + random.random()))
            delay = min(delay * 2, 60.0)

    def _check_served(self, served: str) -> None:
        with self._lock:
            if self._served is None:
                self._served = served
            elif served != self._served:
                raise GatewayError(f"the endpoint answered with {served!r}, not {self._served!r}")

    def served_models(self) -> list[str]:
        data = self._request(self.body([{"role": "user", "content": PROBE_PROMPT}], 16))
        served = str(data.get("model") or "")
        if not served:
            return []
        self._check_served(served)
        return [served]

    def complete(self, messages: list[dict[str, str]], *, seed: int, temperature: float, top_p: float,
                 max_tokens: int) -> Completion:
        body = self.body(messages, max_tokens)
        key = request_key({"api": "anthropic_messages", "body": body, "seed": int(seed)})
        cached = self._cache.get(key)
        if cached is not None and (visible := clean_text(cached.get("text") or "")):
            return Completion(visible, cached["finish_reason"], cached["prompt_tokens"],
                              cached["completion_tokens"], True)
        data = self._request(body)
        served = str(data.get("model") or "")
        self._check_served(served)
        usage = {k: int((data.get("usage") or {}).get(k) or 0) for k in USAGE_KEYS}
        stop = str(data.get("stop_reason") or "")
        record = {
            "text": clean_text("".join(block.get("text", "") for block in data.get("content") or []
                                       if block.get("type") == "text")),
            "finish_reason": STOP_REASONS.get(stop, stop),
            "prompt_tokens": usage["input_tokens"] + usage["cache_creation_input_tokens"]
            + usage["cache_read_input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "served_model": served,
            "usage": usage,
        }
        if not record["text"]:
            raise GatewayError("The gateway returned no visible answer")
        self._cache.put(key, record)
        return Completion(record["text"], record["finish_reason"], record["prompt_tokens"],
                          record["completion_tokens"], False)


@dataclass
class FakeChatClient:
    """Deterministic client for tests: ``respond(messages, seed) -> text``."""

    respond: Callable[[list[dict[str, str]], int], str]
    model: str = "inkling-2-mini-fake"
    cache_dir: str | Path | None = None
    calls: int = 0
    _cache: RequestCache = field(init=False, repr=False)
    _lock: threading.Lock = field(init=False, repr=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._cache = RequestCache(self.cache_dir)

    def served_models(self) -> list[str]:
        return [self.model]

    def complete(self, messages: list[dict[str, str]], *, seed: int, temperature: float, top_p: float,
                 max_tokens: int) -> Completion:
        payload = _payload(self.model, messages, seed, temperature, top_p, max_tokens)
        key = request_key(payload)
        cached = self._cache.get(key)
        if cached is not None:
            return Completion(cached["text"], "stop", 0, 0, True)
        with self._lock:
            self.calls += 1
        text = clean_text(self.respond(messages, seed))
        self._cache.put(key, {"text": text, "finish_reason": "stop", "prompt_tokens": 0, "completion_tokens": 0})
        return Completion(text, "stop", 0, len(text.split()), False)


_FACT_LINE = re.compile(r"^\d+\. (.*)$", re.MULTILINE)
_OTHER_LINE = re.compile(r"^- (.*)$", re.MULTILINE)
_SECTION_LINE = re.compile(r"^\[\[([^\]]+)\]\] About (\d+) words\.", re.MULTILINE)
#: Neutral sentences the fake writer pads a section with (no fact terms, values, or forbidden words).
_FILLER = ("The history was reviewed with the patient today.", "Questions were answered in detail.",
           "The patient agrees with the plan of care discussed.", "Records from earlier visits were reviewed.")


def echo_note(messages: list[dict[str, str]], seed: int) -> str:
    """A fake writer for dry runs and tests: each requested section restates its facts and details (and the
    encounter details, in the first section), padded with neutral sentences to about its word target."""

    user = next(m["content"] for m in messages if m["role"] == "user")
    request = user.split("NOTE TO WRITE:", 1)[1] if "NOTE TO WRITE:" in user else user
    encounter = []
    if "This encounter:" in request:
        block = request.split("This encounter:", 1)[1].split("\n\n", 1)[0]
        encounter = [line for line in _OTHER_LINE.findall(block)]
    heads = list(_SECTION_LINE.finditer(request))
    out = []
    for k, head in enumerate(heads):
        name, words = head.group(1), int(head.group(2))
        block = request[head.end():heads[k + 1].start() if k + 1 < len(heads) else len(request)]
        block = block.split("\nAdded by the record system", 1)[0]
        lines = (encounter if k == 0 else []) + _FACT_LINE.findall(block) + _OTHER_LINE.findall(block)
        sentences = [f"{line}." for line in lines]
        count = sum(len(x.split()) for x in sentences)
        i = seed
        while count < words:
            filler = _FILLER[i % len(_FILLER)]
            sentences.append(filler)
            count += len(filler.split())
            i += 1
        out.append(f"[[{name}]]\n" + " ".join(sentences))
    return "\n\n".join(out)
