"""Writer-family guard (spec section 2).

The writer must belong to a family used nowhere in the training corpora,
priors, or tuning cohorts. IDs matching a denied family are refused even when
they also match an allowed one; ``claude`` (the Claude Haiku 5.5 writer on the
Databricks AI Gateway) and ``inkling`` are allowed; ``llama``, ``mistral``,
and ``glm`` are allowed only as declared fallbacks; anything else is refused.

An OpenAI-compatible server must list the requested model in ``/models``, and
no model it serves may be denied. A gateway endpoint (``client.gateway``) has
no model list; its name and the model ID its probe answer reports are both
checked, and the family is that of the reported ID.
"""

from __future__ import annotations

import re
from typing import Any

DENIED = re.compile(r"nemotron|gemma|gpt[-_]?oss|qwen|qwq", re.IGNORECASE)
ALLOWED = re.compile(r"claude|inkling", re.IGNORECASE)
FALLBACK = re.compile(r"llama|mistral|glm", re.IGNORECASE)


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


def check_writer(client: Any, *, allow_fallback: bool = False) -> dict[str, Any]:
    """Verify the served model before any request; returns the identity for the manifest."""

    served = client.served_models()
    if getattr(client, "gateway", False):
        if len(served) != 1:
            raise WriterRefused(f"gateway endpoint {client.model!r} did not report one served model ({served})")
        checked, family_id = [client.model, served[0]], served[0]
    else:
        if client.model not in served:
            raise WriterRefused(f"requested model {client.model!r} is not served (served: {served})")
        checked, family_id = list(served), client.model
    for model_id in checked:
        if classify(model_id) == "denied":
            raise WriterRefused(f"the endpoint serves a denied family: {model_id!r}")
    family = classify(family_id)
    if family == "allowed" or (family == "fallback" and allow_fallback):
        describe = getattr(client, "describe", None)
        return {"model": client.model, "served": sorted(served), "family": family,
                **(describe() if callable(describe) else {})}
    raise WriterRefused(f"writer {family_id!r} is {family}; allowed: claude, inkling"
                        + (" (fallback families need --allow-fallback-writer)" if family == "fallback" else ""))
