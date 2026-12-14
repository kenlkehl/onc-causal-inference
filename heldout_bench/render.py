"""Single-stage note rendering with QC-driven repair (spec section 5; ``record_realism_v1``).

Each note's narrative sections are requested once; output failing QC gets up
to ``max_repairs`` repair requests that list its problems. When the repairs are
exhausted, the note is requested afresh (with a new seed) up to
``max_restarts`` more times, each with its own repairs. A patient with a note
that still fails is dropped (before any treatment or outcome exists), and
rendering of that patient stops. Request seeds derive from the patient's render
seed, the note index, and the attempt, so cached reruns are byte-identical.

A note that passes is assembled in its planned section order: the writer's
narrative sections, the imported sections' planned text, and copied sections
verbatim from the earlier note they copy, each under a header line in the
patient's header style. Nothing here depends on which model writes the notes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import logging
import math
from typing import Callable

from heldout_bench.prompts import note_messages, repair_messages, requested_words
from heldout_bench.qc import (
    NoteQC,
    PatientQC,
    cancer_patterns,
    check_note,
    contradiction_checks,
    forbidden_patterns,
    ordering_ok,
    parse_sections,
)
from heldout_bench.scaffold import LAB_LABELS, NOTE_TYPES, NoteSpec, NotePlan
from heldout_bench.transport import ChatClient, ReasoningRejected
from heldout_bench.world import DEFICITS

WEIGHT_LOSS = next(item for item in DEFICITS if item.name == "weight_loss")


@dataclass(frozen=True)
class RenderSettings:
    # Inkling 2 Mini generation_config.json sets temperature 1.0 and
    # leaves nucleus sampling unrestricted. Send both values explicitly.
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 3072
    max_repairs: int = 3
    max_restarts: int = 2
    workers: int = 32
    #: Writer length calibration: requested narrative words times this scale (``prompts.requested_words``),
    #: or, for a note type listed in ``narrative_length_scale_type`` (sorted ``(type, scale)`` pairs), its scale.
    narrative_length_scale: float = 1.0
    narrative_length_scale_type: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.max_repairs < 0 or self.max_restarts < 0:
            raise ValueError("max_repairs and max_restarts must be nonnegative")
        if not math.isfinite(self.narrative_length_scale) or self.narrative_length_scale <= 0:
            raise ValueError("narrative_length_scale must be finite and positive")
        seen = set()
        for name, scale in self.narrative_length_scale_type:
            if name in seen:
                raise ValueError(f"Duplicate narrative length scale for {name!r}")
            seen.add(name)
            if name not in NOTE_TYPES or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid narrative length scale for {name!r}: {scale}")

    def length_scale(self, note_type: str) -> float:
        return dict(self.narrative_length_scale_type).get(note_type, self.narrative_length_scale)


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
    #: Replies whose separate reasoning block was dropped (skip-reasoning; the visible answer went to QC).
    reasoning_dropped: int = 0
    #: Whole responses rejected before QC because the answer contained reasoning.
    reasoning_rejected: int = 0
    checked_facts: int = 0
    first_attempt_failed: int = 0
    failed_note: int | None = None
    failure: dict[str, list[str]] = field(default_factory=dict)
    repair_reasons: dict[str, int] = field(default_factory=dict)
    #: Per assembled note: note type, words of its sections, and words of its narrative sections.
    words: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def kept(self) -> bool:
        return self.texts is not None


def request_seed(render_seed: int, note_index: int, attempt: int) -> int:
    digest = hashlib.sha256(f"{render_seed}:{note_index}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


UNDOCUMENTED_PROBLEMS = {
    "pack_years": "The record does not document smoking history: remove every mention of smoking or tobacco",
    "alcohol_per_week": "The record does not document alcohol use: remove every mention of alcohol or drinking",
}


def problems_for(plan: NotePlan, note_index: int, qc: NoteQC) -> list[str]:
    note = plan.notes[note_index]
    texts = {f.fact_id: f.text for f in note.facts}
    out = list(qc.structure)
    out += [f"Missing or not exact: {texts[fid]}" for fid in qc.failed]
    labels = {"ecog": "ECOG performance status", "weight_kg": "body weight"}
    for variable in qc.unlisted:
        if variable == "vital_signs":
            out.append("Remove every vital-sign value; vital signs are recorded separately")
            continue
        label = LAB_LABELS.get(variable) or labels.get(variable) or variable.replace("_", " ")
        out.append(f"Remove every {label} value; the sections you write must not report it")
    findings = {f.variable: (f.kind, f.text) for n in plan.notes for f in n.facts if f.kind in ("causal", "negation")}
    if plan.weight_loss_since is not None:
        # Notes before the six-month loss passes 5% state its absence; a contradiction is a later denial.
        findings["weight_loss"] = ("causal", WEIGHT_LOSS.present_text)
    for variable in qc.contradicted:
        kind, text = findings.get(variable, ("causal", variable.replace("_", " ")))
        if kind == "negation":
            out.append(f"The patient does not have this condition ({text}). Remove every statement that says "
                       "or implies that they have it")
        else:
            out.append(f"The patient has this finding: {text}. Remove every statement that denies or "
                       "contradicts it")
    if qc.forbidden:
        out.append("Remove every mention of: " + ", ".join(sorted({h.lower() for h in qc.forbidden})))
    for name in qc.value_free:
        out.append(f"[[{name}]] is a history section: remove every laboratory value, performance status, body "
                   "weight, and vital sign from it")
    if qc.pre_diagnosis:
        out.append("This note was written before the cancer diagnosis: remove every mention of: "
                   + ", ".join(sorted({h.lower() for h in qc.pre_diagnosis})))
    out += [UNDOCUMENTED_PROBLEMS[v] for v in qc.undocumented]
    return out


def format_header(name: str, style: str) -> str:
    return f"{name.upper()}:" if style == "upper" else f"{name}:"


def assemble_note(plan: NotePlan, note: NoteSpec, narrative: dict[str, str],
                  rendered: dict[int, dict[str, str]]) -> tuple[str, dict[str, str]]:
    """The note's full text and each section's text (``rendered``: earlier notes' section texts)."""

    parts: dict[str, str] = {}
    for section in note.sections:
        if section.source == "narrative":
            text = narrative[section.name]
        elif section.source == "imported":
            text = section.text
        else:
            text = rendered[section.copy_from][section.copy_section or section.name]
        parts[section.name] = text.strip()
    body = "\n\n".join(f"{format_header(name, plan.header_style)}\n{text}" for name, text in parts.items())
    return f"{note.header}\n{body}", parts


def note_text(header: str, body: str) -> str:
    return f"{header}\n{body.strip()}"


def render_patient(plan: NotePlan, client: ChatClient, context_key: str, render_seed: int,
                   settings: RenderSettings = RenderSettings()) -> RenderedPatient:
    patterns = forbidden_patterns(context_key)
    opposite = contradiction_checks(plan)
    cancer = cancer_patterns(context_key)
    texts: list[str] = []
    note_qcs: list[NoteQC] = []
    narratives: dict[int, dict[str, str]] = {}
    rendered: dict[int, dict[str, str]] = {}
    result = RenderedPatient(plan.patient_id, None, PatientQC([], ordering_ok(plan)))
    sampling = dict(temperature=settings.temperature, top_p=settings.top_p, max_tokens=settings.max_tokens)
    per_restart = settings.max_repairs + 1
    for note in plan.notes:
        expected = [s.name for s in note.narrative_sections()]
        scale = settings.length_scale(note.note_type)

        def run(body: str) -> tuple[dict[str, str], NoteQC]:
            sections, structure = parse_sections(body, expected)
            return sections, check_note(note, sections, patterns, opposite, structure=structure, cancer=cancer,
                                        undocumented=plan.undocumented)

        checked = sum(f.check is not None and f.placement == "narrative" for f in note.facts)
        result.checked_facts += checked
        for restart in range(settings.max_restarts + 1):
            if restart:
                result.restarts += 1
            base = restart * per_restart
            messages = note_messages(plan, note, narratives, scale)
            for attempt in range(per_restart):
                seed = request_seed(render_seed, note.index, base + attempt)
                try:
                    completion = client.complete(messages, seed=seed, **sampling)
                except ReasoningRejected as exc:
                    # Never quote a rejected response in a repair prompt. The next
                    # restart uses the original messages and a fresh deterministic seed.
                    _account(result, exc.usage)
                    result.reasoning_rejected += 1
                    if not restart and not attempt:
                        result.first_attempt_failed += checked
                    qc = NoteQC(note.index, structure=["reasoning in writer response"])
                    logging.getLogger(__name__).warning(
                        "Discarded reasoning in %s response (restart %d/%d, repair %d)",
                        note.note_type, restart, settings.max_restarts, attempt)
                    break
                body = completion.text
                _account(result, completion)
                sections, qc = run(body)
                if not restart and not attempt:
                    result.first_attempt_failed += len(qc.failed)
                if qc.passed or attempt == settings.max_repairs:
                    break
                result.repairs += 1
                for reason in NoteQC.REASONS:
                    for item in getattr(qc, reason):
                        key = ("structure" if reason == "structure" else
                               f"{reason}:{item.lower() if reason in ('forbidden', 'pre_diagnosis') else item}")
                        result.repair_reasons[key] = result.repair_reasons.get(key, 0) + 1
                messages = repair_messages(plan, note, narratives, body, problems_for(plan, note.index, qc), scale)
            if qc.passed:
                break
        note_qcs.append(qc)
        if not qc.passed:
            result.qc = PatientQC(note_qcs, result.qc.ordering)
            result.failed_note = note.index
            result.failure = {reason: list(getattr(qc, reason)) for reason in NoteQC.REASONS}
            return result
        narratives[note.index] = {name: sections[name] for name in expected}
        text, parts = assemble_note(plan, note, narratives[note.index], rendered)
        rendered[note.index] = parts
        texts.append(text)
        result.words.append((note.note_type, sum(len(t.split()) for t in parts.values()),
                             sum(len(narratives[note.index][n].split()) for n in expected)))
    result.qc = PatientQC(note_qcs, result.qc.ordering)
    if result.qc.passed:
        result.texts = texts
    else:
        result.words = []
    return result


def _account(result: RenderedPatient, completion) -> None:
    result.requests += 1
    result.prompt_tokens += completion.prompt_tokens
    result.completion_tokens += completion.completion_tokens
    result.cached += int(completion.cached)
    result.truncated += int(completion.finish_reason == "length")
    result.reasoning_dropped += int(getattr(completion, "reasoning_dropped", False))


def _planned_work(plan: NotePlan, settings: RenderSettings) -> tuple[int, int]:
    """Estimate decode work using only the narrative the writer will be asked to supply."""
    words = 0
    for note in plan.notes:
        scale = settings.length_scale(note.note_type)
        words += sum(requested_words(section.words, scale) for section in note.narrative_sections())
    return words, len(plan.notes)


def render_corpus(
    plans: list[NotePlan],
    client: ChatClient,
    context_key: str,
    render_seeds: list[int],
    settings: RenderSettings = RenderSettings(),
    progress: Callable[[int, int], None] | None = None,
) -> list[RenderedPatient]:
    """Start the longest charts first within a block, returning every result in input order."""
    if len(plans) != len(render_seeds):
        raise ValueError("each patient plan requires one render seed")
    # Keep the original indices for seeds, QC, row alignment and downstream sampling.
    # Ties retain input order. A patient's notes and retries still run sequentially.
    order = sorted(range(len(plans)), key=lambda i: _planned_work(plans[i], settings), reverse=True)
    with ThreadPoolExecutor(max_workers=max(1, settings.workers)) as pool:
        jobs = {i: pool.submit(render_patient, plans[i], client, context_key, render_seeds[i], settings)
                for i in order}
        for done, future in enumerate(as_completed(jobs.values()), 1):
            future.result()  # Surface a failure as soon as the task finishes.
            if progress is not None:
                progress(done, len(plans))
    return [jobs[i].result() for i in range(len(plans))]
