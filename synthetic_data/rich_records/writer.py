"""Note writers: an OpenAI-compatible HTTP writer with a family guard, a request cache, and a fake writer.

The HTTP writer speaks the chat-completions protocol to one or more base URLs, checks the served
model on each server's ``/models`` list, and accepts only the gpt-oss, Nemotron, Gemma, and Qwen families
(Claude and Inkling are always refused). Every request carries its own seed, and responses are
cached on disk under the SHA-256 of the writer identity and the request body, so interrupted
runs resume and reruns reproduce the same bytes. Corpus generation caches through one
append-only JSONL file per shard (``CachedWriter.shard``: ``CACHE/shards/{cohort}/part-NNNNN.jsonl``),
so a corpus of hundreds of thousands of patients leaves one cache file per shard rather than one
per request; a shard's file also reads responses from the per-request layout
(``CACHE/{key[:2]}/{key}.json``) that ``CachedWriter.complete`` writes. The fake writer echoes each
section's facts and neutral filler; it exists for tests and offline pilots of the pipeline.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import multiprocessing
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compose import NotePlan, words
from .qc import END_KEY

ACCEPTED_FAMILIES = {
    "gpt-oss": re.compile(r"gpt[-_ ]?oss", re.IGNORECASE),
    "gemma": re.compile(r"gemma", re.IGNORECASE),
    "nemotron": re.compile(r"nemotron", re.IGNORECASE),
    "qwen": re.compile(r"qwen", re.IGNORECASE),
}
REFUSED_FAMILIES = re.compile(r"claude|anthropic|opus|sonnet|haiku|inkling", re.IGNORECASE)
FAKE_WRITER_VERSION = "rich_records_fake_writer_v1"


class WriterText(str):
    """A string with optional usage from the API, preserved across cache hits."""

    def __new__(cls, text, completion_tokens=None):
        if not isinstance(text, str) or not text.strip():
            raise WriterError("writer returned no visible text")
        obj = super().__new__(cls, text)
        obj.completion_tokens = completion_tokens
        return obj


def _entry(key, response):
    if not isinstance(response, str) or not response.strip():
        raise WriterError("writer returned no visible text")
    return {"key": key, "response": response, "completion_tokens": getattr(response, "completion_tokens", None)}


class WriterRefused(ValueError):
    """The requested or served model is outside the accepted writer families."""


class WriterError(RuntimeError):
    """A writer request failed after its retries."""


def writer_family(*names: str) -> str:
    """The accepted family shared by every non-empty name; refuses Claude, Inkling, and unknown families."""
    names = [str(n) for n in names if n]
    if not names:
        raise WriterRefused("no writer model name was given")
    for name in names:
        if REFUSED_FAMILIES.search(name):
            raise WriterRefused(f"writer model {name!r} belongs to a refused family (Claude or Inkling)")
    families = set()
    for name in names:
        hits = {fam for fam, pat in ACCEPTED_FAMILIES.items() if pat.search(name)}
        if len(hits) > 1:
            raise WriterRefused(f"writer model {name!r} matches more than one family: {sorted(hits)}")
        families |= hits
    if not families:
        raise WriterRefused(f"writer model {names[0]!r} is not gpt-oss, Nemotron, Gemma, or Qwen")
    if len(families) > 1:
        raise WriterRefused(f"writer model names disagree on the family: {sorted(families)}")
    return families.pop()


@dataclass
class WriterSettings:
    # Resolve after connecting, since endpoints can advertise a model under an alias.
    temperature: float | None = None
    top_p: float = 0.95
    max_tokens: int = 3072
    request_extra: dict = field(default_factory=dict)
    enable_thinking: bool = False

    def as_dict(self) -> dict:
        return {"temperature": self.temperature, "top_p": self.top_p, "max_tokens": self.max_tokens,
                "request_extra": dict(self.request_extra), "enable_thinking": self.enable_thinking}


@dataclass
class WriterRequest:
    messages: list
    seed: int
    route: int = 0
    plan: NotePlan | None = None


def request_seed(*parts) -> int:
    digest = hashlib.sha256(":".join(str(p) for p in ("rich_records_request", *parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


class _ReplicaPool:
    """Outstanding HTTP attempts for one model, shared by the renderer's spawned processes."""

    def __init__(self, size: int):
        ctx = multiprocessing.get_context("spawn")
        self._lock = ctx.Lock()
        self._active = ctx.Array("i", size, lock=False)
        self._retry_at = ctx.Array("d", size, lock=False)
        self._cursor = ctx.Value("i", 0, lock=False)

    def acquire(self, tried: set[int]) -> int:
        # Reserve before dropping the lock so concurrent callers see one another.
        # Rotate ties, including when a single patient is the only work left.
        with self._lock:
            size = len(self._active)
            now = time.monotonic()
            candidates = (i for i in range(size) if i not in tried)
            index = min(candidates, key=lambda i: (
                self._retry_at[i] > now, self._active[i], (i - self._cursor.value) % size,
            ))
            self._active[index] += 1
            self._cursor.value = (index + 1) % size
            return index

    def release(self, index: int, unavailable: bool) -> None:
        with self._lock:
            self._active[index] -= 1
            # A failing server can look permanently idle. Prefer its peers for
            # a few seconds, without blocking when every replica has failed.
            if unavailable:
                self._retry_at[index] = time.monotonic() + 5.0


class HTTPWriter:
    """OpenAI-compatible chat completions over one or more base URLs."""

    def __init__(self, base_urls: list[str], model: str | None, settings: WriterSettings,
                 api_key: str | None = None, timeout: float = 600.0, retries: int = 5):
        if not base_urls:
            raise ValueError("the HTTP writer needs at least one base URL")
        self.base_urls = [u.rstrip("/") for u in base_urls]
        self._replicas = _ReplicaPool(len(base_urls)) if len(base_urls) > 1 else None
        self.requested_model = model
        self.settings = settings
        self.api_key = api_key or "EMPTY"
        self.timeout = timeout
        self.retries = retries
        self.model: str | None = None
        self.family: str | None = None
        self.served: list = []
        if model:
            writer_family(model)

    def _get(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - configured server URL
            return json.loads(resp.read().decode())

    def connect(self) -> dict:
        """Check every server's served models and the family guard; return the writer identity."""
        served = []
        for url in self.base_urls:
            listing = self._get(url + "/models")
            entries = listing.get("data") or []
            ids = [str(e.get("id")) for e in entries if e.get("id")]
            if self.requested_model:
                if self.requested_model not in ids:
                    raise WriterError(f"server {len(served) + 1} does not serve {self.requested_model!r}")
                entry = next(e for e in entries if str(e.get("id")) == self.requested_model)
            else:
                if len(ids) != 1:
                    raise WriterError("the server lists several models; name one with --model")
                entry = entries[0]
            served.append({"id": str(entry.get("id")), "root": str(entry.get("root") or entry.get("id"))})
        names = sorted({s["id"] for s in served})
        if len(names) != 1:
            raise WriterError(f"the servers serve different model IDs: {names}")
        roots = sorted({s["root"] for s in served})
        if len(roots) != 1:
            raise WriterError(f"the servers serve different model roots: {roots}")
        self.family = writer_family(names[0], roots[0])
        self.model = names[0]
        self.served = [{"id": names[0], "root": roots[0]}]
        return self.identity()

    def identity(self) -> dict:
        return self.cache_identity()

    def cache_identity(self) -> dict:
        return {"kind": "openai_chat", "family": self.family, "model": self.model, "served": self.served}

    def effective_settings(self) -> dict:
        body = self.request_body([], 0)
        body.pop("messages")
        body.pop("seed")
        body.pop("model")
        return body

    def request_body(self, messages: list, seed: int) -> dict:
        s = self.settings
        name = f"{self.model} {self.served[0]['root'] if self.served else ''}"
        gemma4 = self.family == "gemma" and re.search(r"gemma[-_ .]?4(?!\d)", name, re.I)
        temperature = s.temperature if s.temperature is not None else (1.0 if gemma4 else 0.7)
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature,
                                "top_p": s.top_p, "max_tokens": s.max_tokens, "seed": seed}
        from ..llm_client import is_nemotron_3_5, nemotron_3_5_extra_body

        if is_nemotron_3_5(name):
            body["temperature"] = 1.0
            body.update(nemotron_3_5_extra_body(enable_thinking=s.enable_thinking))
        elif self.family in ("nemotron", "qwen", "gemma"):
            body["chat_template_kwargs"] = {"enable_thinking": s.enable_thinking}
            if gemma4:
                # Google Gemma 4 IT, including NVIDIA's NVFP4 release. Pin the
                # cutoff in the request, manifest and response cache key.
                body["top_k"] = 64
        elif self.family == "gpt-oss":
            body["reasoning_effort"] = "medium" if s.enable_thinking else "low"
        if {"model", "messages", "seed"} & s.request_extra.keys():
            raise WriterRefused("request_extra cannot override the model, messages or seed")
        body.update(s.request_extra)
        return body

    def complete(self, request: WriterRequest) -> str:
        if self.model is None:
            raise WriterError("connect() must run before the first request")
        payload = _canonical(self.request_body(request.messages, request.seed))
        last_error = None
        tried: set[int] = set()
        for attempt in range(self.retries):
            if len(tried) == len(self.base_urls):
                tried.clear()
            unavailable = False
            index = self._replicas.acquire(tried) if self._replicas else 0
            try:
                tried.add(index)
                url = self.base_urls[index]
                req = urllib.request.Request(url + "/chat/completions", data=payload, method="POST", headers={
                    "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                    data = json.loads(resp.read().decode())
                if data.get("model") and data["model"] != self.model:
                    raise WriterRefused(f"expected {self.model!r}, server returned {data['model']!r}")
                message = (data.get("choices") or [{}])[0].get("message") or {}
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return WriterText(content, (data.get("usage") or {}).get("completion_tokens"))
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                last_error = "reasoning only" if reasoning else "empty content"
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                if exc.code < 500 and exc.code != 429:
                    raise WriterError(f"the writer server refused the request ({last_error})") from exc
                unavailable = True
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_error = type(exc).__name__
                unavailable = True
            finally:
                if self._replicas:
                    self._replicas.release(index, unavailable)
            if attempt + 1 < self.retries:
                time.sleep(min(60.0, 2.0 ** attempt))
        raise WriterError(f"the writer request failed after {self.retries} attempts ({last_error})")


_CLINICIAN_FILLER = (
    "The history was reviewed with the patient today.",
    "Questions were answered, and the patient voiced understanding.",
    "The patient was encouraged to call with any new concerns.",
    "Current symptoms and daily activities were discussed in detail.",
    "The patient appeared comfortable during the conversation.",
    "Home routines and the people who help at home were reviewed.",
    "Interval events were reviewed together with the patient.",
    "Follow-up with the care team was confirmed.",
    "The patient described sleep, eating, and activity over the past weeks.",
    "Contact information for the clinic was reviewed again.",
)
_PATIENT_FILLER = (
    "I wanted to let you know how I have been doing this week.",
    "I am trying to keep up with my usual routine at home.",
    "Thank you for getting back to me so quickly.",
    "Please let me know if I should do anything differently.",
    "My family has been helping me keep track of things.",
    "I just want to make sure I am doing the right thing.",
)


class FakeWriter:
    """Deterministic offline writer: each section states its facts verbatim, then neutral filler."""

    family = "fake"
    model = "fake-echo-writer"

    def connect(self) -> dict:
        return self.identity()

    def identity(self) -> dict:
        return {"kind": "fake", "family": self.family, "model": self.model, "version": FAKE_WRITER_VERSION}

    def cache_identity(self) -> dict:
        return self.identity()

    def effective_settings(self) -> dict:
        return {}

    def request_body(self, messages: list, seed: int) -> dict:
        return {"messages": messages, "seed": seed}

    def complete(self, request: WriterRequest) -> str:
        plan = request.plan
        if plan is None:
            raise WriterError("the fake writer needs the note plan")
        out = []
        for k, s in enumerate(plan.narrative_sections):
            patient = s.voice == "patient"
            parts = ["I am writing about how I have been feeling."] if patient else []
            for f in s.facts:
                if not f.checked or f.kind == "context":
                    continue
                if f.kind == "sentence":
                    parts.append(f.text if f.text.endswith(".") else f.text + ".")
                elif f.kind == "term":
                    parts.append(f"Documented: {f.terms[0]}.")
                else:
                    parts.append(f"Noted: {f.text}.")
            filler = _PATIENT_FILLER if patient else _CLINICIAN_FILLER
            i = (request.seed + 7 * k) % len(filler)
            while words(" ".join(parts)) < s.target_words:
                parts.append(filler[i % len(filler)])
                i += 1
            out.append(f"<<<{s.key}>>>\n" + " ".join(parts))
        out.append(f"<<<{END_KEY}>>>")
        return "\n".join(out)


class MixedWriter:
    """One writer per patient, including retries. The routing hash is independent of shard order."""

    family = "mixed"

    def __init__(self, nemotron: HTTPWriter, gemma: HTTPWriter, gemma_share: float, seed: int):
        if not 0 < gemma_share < 1:
            raise ValueError("gemma_share must be strictly between zero and one")
        self.members = {"nemotron": nemotron, "gemma": gemma}
        self.gemma_share = gemma_share
        self.seed = seed

    def connect(self) -> dict:
        for family, member in self.members.items():
            member.connect()
            if member.family != family:
                raise WriterRefused(f"expected {family}, got {member.family}")
        return self.identity()

    def identity(self) -> dict:
        return {"kind": "patient_mixture_v1", "family": self.family, "seed": self.seed,
                "gemma_share": self.gemma_share, "members": {k: v.identity() for k, v in self.members.items()}}

    def effective_settings(self) -> dict:
        return {k: v.effective_settings() for k, v in self.members.items()}

    def for_patient(self, patient_id: int) -> HTTPWriter:
        u = request_seed("writer", self.seed, patient_id) / (1 << 31)
        return self.members["gemma" if u < self.gemma_share else "nemotron"]

    def complete(self, request: WriterRequest) -> str:
        return self.for_patient(request.route).complete(request)


class CachedWriter:
    """Wraps a writer with an on-disk response cache keyed by the SHA-256 of identity and request."""

    def __init__(self, writer, cache_dir: Path | str | None):
        self.writer = writer
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._request_prefixes: set[str] = set()

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def key(self, request: WriterRequest) -> str:
        member = self.writer.for_patient(request.route) if isinstance(self.writer, MixedWriter) else self.writer
        body = member.request_body(request.messages, request.seed)
        return hashlib.sha256(_canonical({"identity": member.cache_identity(), "body": body})).hexdigest()

    def _read_request_file(self, key: str) -> str | None:
        path = self.cache_dir / key[:2] / f"{key}.json"
        try:
            row = json.loads(path.read_text())
            return WriterText(row["response"], row.get("completion_tokens"))
        except (OSError, ValueError, KeyError, TypeError, WriterError):
            return None

    def _count(self, hit: bool) -> None:
        with self._lock:
            if hit:
                self.hits += 1
            else:
                self.misses += 1

    def shard(self, name: str) -> ShardCache:
        """A view of this cache for one shard (``name`` like ``{cohort}/part-NNNNN``): one append-only file."""

        return ShardCache(self, name)

    def complete(self, request: WriterRequest) -> str:
        if self.cache_dir is None:
            return self.writer.complete(request)
        key = self.key(request)
        cached = self._read_request_file(key)
        if cached is not None:
            self._count(True)
            return cached
        response = self.writer.complete(request)
        path = self.cache_dir / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(_entry(key, response), ensure_ascii=False))
        os.replace(tmp, path)
        with self._lock:
            self._request_prefixes.add(key[:2])
            self.misses += 1
        return response


class ShardCache:
    """One shard's view of a :class:`CachedWriter`: responses in ``CACHE/shards/{name}.jsonl``.

    The file is read once, on the shard's first request (a line that does not parse, such as one cut
    off by an interrupted run, is skipped and its request sent again). A missing key falls back to
    the per-request layout if its prefix exists. New responses are appended, flushed and kept in memory
    until :meth:`close`, which syncs the file. Threads rendering the shard's patients share the view."""

    def __init__(self, parent: CachedWriter, name: str):
        self.parent = parent
        self.path = parent.cache_dir / "shards" / f"{name}.jsonl" if parent.cache_dir else None
        # One directory listing per shard avoids a remote lookup on every new
        # request. Pick up other writers' prefixes when opening the next shard.
        if parent.cache_dir is not None:
            try:
                prefixes = {p for p in os.listdir(parent.cache_dir) if re.fullmatch(r"[0-9a-f]{2}", p)}
            except FileNotFoundError:
                prefixes = set()
            with parent._lock:
                parent._request_prefixes.update(prefixes)
        self._entries: dict[str, str] | None = None
        self._handle = None
        self._clean_end = 0
        self._lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.parent, name)

    def _load(self) -> dict[str, str]:
        if self._entries is None:
            self._entries = {}
            if self.path.exists():
                with self.path.open("rb") as source:
                    fcntl.flock(source, fcntl.LOCK_SH)
                    for line in source:
                        try:
                            row = json.loads(line.decode("utf-8"))
                            self._entries[row["key"]] = WriterText(row["response"], row.get("completion_tokens"))
                        except (ValueError, KeyError, TypeError, WriterError):
                            continue
        return self._entries

    @staticmethod
    def _repair_tail(handle, end: int) -> None:
        """With the append lock held, preserve complete records and remove only a torn final line."""
        handle.seek(end - 1)
        if handle.read(1) == b"\n":
            return
        # Back up one chunk at a time until the final record's start.
        start = end
        while start:
            size = min(8192, start)
            start -= size
            handle.seek(start)
            pos = handle.read(size).rfind(b"\n")
            if pos >= 0:
                start += pos + 1
                break
        handle.seek(start)
        try:
            json.loads(handle.read().decode("utf-8"))
        except ValueError:  # includes UnicodeDecodeError
            handle.truncate(start)
        else:
            handle.write(b"\n")

    def complete(self, request: WriterRequest) -> str:
        if self.path is None:
            return self.parent.writer.complete(request)
        key = self.parent.key(request)
        with self._lock:
            cached = self._load().get(key)
        if cached is None and key[:2] in self.parent._request_prefixes:
            cached = self.parent._read_request_file(key)
        if cached is not None:
            self.parent._count(True)
            return cached
        response = self.parent.writer.complete(request)
        line = json.dumps(_entry(key, response), ensure_ascii=False) + "\n"
        with self._lock:
            if self._handle is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self.path.open("a+b")
            handle = self._handle
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                end = handle.seek(0, os.SEEK_END)
                if end and end != self._clean_end:
                    self._repair_tail(handle, end)
                handle.write(line.encode("utf-8"))
                handle.flush()
                self._clean_end = handle.tell()
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
            self._load()[key] = response
        self.parent._count(False)
        return response

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                os.fsync(self._handle.fileno())
                self._handle.close()
                self._handle = None
                self._clean_end = 0
            self._entries = None


__all__ = ["CachedWriter", "FakeWriter", "HTTPWriter", "MixedWriter", "ShardCache", "WriterError", "WriterRefused", "WriterRequest",
           "WriterSettings", "request_seed", "writer_family"]
