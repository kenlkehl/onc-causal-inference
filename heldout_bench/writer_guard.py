"""Writer-family guard (spec section 2).

The note writer is not fixed: any model whose family was used nowhere in the
training corpora, priors, or tuning cohorts may write, through an
OpenAI-compatible server (for example an open-weights model under vLLM) or a
Claude endpoint of the Databricks AI Gateway. IDs matching a denied family
(``nemotron``, ``gemma``, ``gpt-oss``, ``qwen``, ``qwq``: the families that
wrote or embedded training and tuning text) are always refused, even when they
also match an allowed one. ``claude`` and ``inkling`` are allowed. ``llama``,
``mistral``, and ``glm`` (``fallback``) and any other family (``unknown``) are
allowed only when the caller declares them (``allow_other=True``,
``--allow-other-writer``); the family class is recorded in every corpus
manifest.

An OpenAI-compatible server must list the requested model in ``/models``, and
no model it serves, by name or by ``root`` (the weights a served name aliases),
may be denied. The family is the more restrictive of the requested name's and
its root's, a root that names no known family (for example a bare weights path)
leaving the name's; ``OpenAIChatClient`` also refuses a response whose
``model`` is another served name of a different family class. A gateway endpoint (``client.gateway``) has
no model list; its name and the model ID its probe answer reports are both
checked, and the family is that of the reported ID.
"""

from __future__ import annotations

import re
from typing import Any

DENIED = re.compile(r"nemotron|gemma|gpt[-_]?oss|qwen|qwq", re.IGNORECASE)
ALLOWED = re.compile(r"claude|inkling", re.IGNORECASE)
FALLBACK = re.compile(r"llama|mistral|glm", re.IGNORECASE)
RESTRICTIVENESS = {"allowed": 0, "fallback": 1, "unknown": 2, "denied": 3}


class WriterRefused(RuntimeError):
    """The served writer is not an allowed family."""


def classify(model_id: str) -> str:
    if DENIED.search(model_id):
        return "denied"
    if ALLOWED.search(model_id):
        return "allowed"
    if FALLBACK.search(model_id):
        return "fallback"
    return "unknown"


def check_writer(client: Any, *, allow_other: bool = False, allow_fallback: bool = False) -> dict[str, Any]:
    """Verify the served model before any request; returns the identity for the manifest.

    ``allow_fallback`` (the older name) is the same declaration as ``allow_other``.
    """

    allow_other = allow_other or allow_fallback
    served = client.served_models()
    root = None
    if getattr(client, "gateway", False):
        if len(served) != 1:
            raise WriterRefused(f"gateway endpoint {client.model!r} did not report one served model ({served})")
        checked, family_id = [client.model, served[0]], served[0]
    else:
        if client.model not in served:
            raise WriterRefused(f"requested model {client.model!r} is not served (served: {served})")
        checked, family_id = list(served), client.model
        served_root = getattr(client, "served_root", None)
        root = served_root() if callable(served_root) else None
        if root and classify(root) != "unknown" and \
                RESTRICTIVENESS[classify(root)] > RESTRICTIVENESS[classify(family_id)]:
            family_id = root
    for model_id in checked:
        if classify(model_id) == "denied":
            raise WriterRefused(f"the endpoint serves a denied family: {model_id!r}")
    family = classify(family_id)
    if family == "allowed" or (family in ("fallback", "unknown") and allow_other):
        if getattr(client, "skip_reasoning", False):
            client.probe_skip_reasoning()
        describe = getattr(client, "describe", None)
        identity = {"model": client.model, "served": sorted(served), "family": family}
        if root and root != client.model:
            identity["root"] = root
        return {**identity, **(describe() if callable(describe) else {})}
    raise WriterRefused(f"writer {family_id!r} is {family}; allowed without a declaration: claude, inkling "
                        "(declare any other family that is not denied with --allow-other-writer)")
