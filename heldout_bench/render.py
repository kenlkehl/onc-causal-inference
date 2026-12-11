"""Single-stage note rendering with QC-driven repair (spec section 5).

Each note is requested once; a note failing QC gets up to ``max_repairs``
repair requests that list its problems. When the repairs are exhausted, the
note is requested afresh (with a new seed) up to ``max_restarts`` more times,
each with its own repairs. A patient with a note that still fails is dropped
(before any treatment or outcome exists), and rendering of that patient stops.
Request seeds derive from the patient's render seed, the note index, and the
attempt, so cached reruns are byte-identical. Nothing here depends on which
model writes the notes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
from typing import Callable

from heldout_bench.prompts import note_messages, repair_messages
from heldout_bench.qc import NoteQC, PatientQC, check_note, contradiction_checks, forbidden_patterns, ordering_ok
from heldout_bench.scaffold import LAB_LABELS, NotePlan
from heldout_bench.transport import ChatClient


@dataclass(frozen=True)
class RenderSettings:
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 2048
    max_repairs: int = 3
    max_restarts: int = 2
    workers: int = 32


@dataclass
class RenderedPatient:
    patient_id: str
    texts: list[str] | None
    qc: PatientQC
    requests: int = 0
    repairs: int = 0
    restarts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: int = 0
    truncated: int = 0
    checked_facts: int = 0
    first_attempt_failed: int = 0
    failed_note: int | None = None
    failure: dict[str, list[str]] = field(default_factory=dict)
    repair_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def kept(self) -> bool:
        return self.texts is not None


def request_seed(render_seed: int, note_index: int, attempt: int) -> int:
    digest = hashlib.sha256(f"{render_seed}:{note_index}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def problems_for(plan: NotePlan, note_index: int, qc: NoteQC) -> list[str]:
    note = plan.notes[note_index]
    texts = {f.fact_id: f.text for f in note.facts}
    out = [f"Missing or not exact: {texts[fid]}" for fid in qc.failed]
    labels = {"ecog": "ECOG performance status", "weight_kg": "body weight"}
    for variable in qc.unlisted:
        label = LAB_LABELS.get(variable) or labels.get(variable) or variable.replace("_", " ")
        out.append(f"Remove every {label} value; this note must not report it")
    findings = {f.variable: (f.kind, f.text) for n in plan.notes for f in n.facts if f.kind in ("causal", "negation")}
    for variable in qc.contradicted:
        kind, text = findings.get(variable, ("causal", variable.replace("_", " ")))
        if kind == "negation":
            out.append(f"The patient does not have this condition ({text}). Remove every statement that says "
                       "or implies that they have it")
        else:
            out.append(f"The patient has this finding: {text}. Remove every statement that denies or "
                       "contradicts it")
    if qc.forbidden:
        out.append("Remove every mention of: " + ", ".join(sorted(set(h.lower() for h in qc.forbidden))))
    return out


def note_text(header: str, body: str) -> str:
    return f"{header}\n{body.strip()}"


def render_patient(plan: NotePlan, client: ChatClient, context_key: str, render_seed: int,
                   settings: RenderSettings = RenderSettings()) -> RenderedPatient:
    patterns = forbidden_patterns(context_key)
    opposite = contradiction_checks(plan)
    texts: list[str] = []
    note_qcs: list[NoteQC] = []
    result = RenderedPatient(plan.patient_id, None, PatientQC([], ordering_ok(plan)))
    sampling = dict(temperature=settings.temperature, top_p=settings.top_p, max_tokens=settings.max_tokens)
    per_restart = settings.max_repairs + 1
    for note in plan.notes:
        first = True
        for restart in range(settings.max_restarts + 1):
            if restart:
                result.restarts += 1
            base = restart * per_restart
            completion = client.complete(note_messages(plan, note),
                                         seed=request_seed(render_seed, note.index, base), **sampling)
            body = completion.text
            _account(result, completion)
            qc = check_note(note, body, patterns, opposite)
            if first:
                result.checked_facts += sum(f.check is not None for f in note.facts)
                result.first_attempt_failed += len(qc.failed)
                first = False
            attempt = 0
            while not qc.passed and attempt < settings.max_repairs:
                attempt += 1
                result.repairs += 1
                for reason in ("failed", "forbidden", "unlisted", "contradicted"):
                    for item in getattr(qc, reason):
                        key = f"{reason}:{item.lower() if reason == 'forbidden' else item}"
                        result.repair_reasons[key] = result.repair_reasons.get(key, 0) + 1
                messages = repair_messages(plan, note, body, problems_for(plan, note.index, qc))
                completion = client.complete(messages, seed=request_seed(render_seed, note.index, base + attempt),
                                             **sampling)
                body = completion.text
                _account(result, completion)
                qc = check_note(note, body, patterns, opposite)
            if qc.passed:
                break
        note_qcs.append(qc)
        if not qc.passed:
            result.qc = PatientQC(note_qcs, result.qc.ordering)
            result.failed_note = note.index
            result.failure = {"failed": qc.failed, "forbidden": qc.forbidden, "unlisted": qc.unlisted,
                              "contradicted": qc.contradicted}
            return result
        texts.append(note_text(note.header, body))
    result.qc = PatientQC(note_qcs, result.qc.ordering)
    if result.qc.passed:
        result.texts = texts
    return result


def _account(result: RenderedPatient, completion) -> None:
    result.requests += 1
    result.prompt_tokens += completion.prompt_tokens
    result.completion_tokens += completion.completion_tokens
    result.cached += int(completion.cached)
    result.truncated += int(completion.finish_reason == "length")


def render_corpus(
    plans: list[NotePlan],
    client: ChatClient,
    context_key: str,
    render_seeds: list[int],
    settings: RenderSettings = RenderSettings(),
    progress: Callable[[int, int], None] | None = None,
) -> list[RenderedPatient]:
    """Render every plan (thread pool; order of the results follows ``plans``)."""

    out: list[RenderedPatient | None] = [None] * len(plans)

    def work(i: int) -> tuple[int, RenderedPatient]:
        return i, render_patient(plans[i], client, context_key, render_seeds[i], settings)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, settings.workers)) as pool:
        for i, rendered in pool.map(work, range(len(plans))):
            out[i] = rendered
            done += 1
            if progress is not None:
                progress(done, len(plans))
    return [r for r in out if r is not None]
