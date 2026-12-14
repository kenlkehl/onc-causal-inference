"""Corpus generation: simulate, compose, render with QC and repairs, and write versioned shards.

Output layout (``rich_records_v1``)::

    OUT/run.json                                   run identity (resume refuses a mismatch)
    OUT/manifest.json                              versions, writer, cohorts, counts, measurement, drop rule,
                                                   hashes (written only when QC dropped at most 10% of
                                                   each cohort's patients; otherwise OUT/drop_report.json)
    OUT/cohorts/{question_id}/cohort.json          cohort definition (disease features, cancer, ICD-10-CM)
    OUT/cohorts/{question_id}/records/part-NNNNN.parquet     kept patients' rows (canonical row schema)
    OUT/cohorts/{question_id}/documented/part-NNNNN.parquet  documented columns of the kept patients
    OUT/cohorts/{question_id}/notes_index/part-NNNNN.parquet every planned note: type, day, words, QC
    OUT/cohorts/{question_id}/qc/part-NNNNN.jsonl            per-note QC attempts of every patient
    OUT/cohorts/{question_id}/done/part-NNNNN.json           shard completion marker with file hashes
    OUT/oracle/{question_id}/cohort_oracle.json    feature loadings (latent truth, evaluation only)
    OUT/oracle/{question_id}/part-NNNNN.parquet    per-patient latent truth (``true_*`` columns)
    OUT/cache/shards/{question_id}/part-NNNNN.jsonl writer responses of one shard (default cache location)
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
from multiprocessing.connection import wait as wait_for_pipes
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .cohorts import CohortSpec, build_cohorts
from .compose import COPIED, IMPORTED, Composer, words
from .contract import CONTRACT_VERSION, MAX_DROP_FRACTION, NOTE_TYPES, SCHEMA_VERSION
from .documented import documented_frame, documented_row, notes_meta
from .prompts import requested_words, PROMPT_VERSION, PromptState, build_messages, patient_header, repair_messages, timeline_entry
from .qc import CHECKS, check_note, code_problems, truth_for
from .record import build_record, records_table
from .simulate import SYMPTOMS, feature_loading, simulate_patient
from .stats import KEPT_BUCKETS, NoteStats, bucket_label, profile
from .writer import CachedWriter, WriterRequest, request_seed

PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass
class GenerateConfig:
    output: Path
    question_ids: list | None = None
    limit: int | None = None
    patients_per_cohort: int = 500
    seed: int = 20261211
    shard_size: int = 50
    workers: int = 8
    imported_lab_share: float = 0.75
    vary_documentation: bool = False
    feature_count: int = 8
    narrative_length_scale: float = 1.0
    #: Note type -> length scale replacing ``narrative_length_scale`` for that type's notes.
    narrative_length_scale_by_type: dict = field(default_factory=dict)
    max_repairs: int = 3
    max_restarts: int = 2
    bank_path: Path | None = None
    #: (smallest, largest): cohort sizes log-spaced over the run's cohorts, assigned by the seed
    #: (``cohort_sizes_for``); replaces ``patients_per_cohort``.
    cohort_size_range: tuple | None = None
    #: Cohort ID -> patients, for every cohort of the run; replaces ``patients_per_cohort``.
    cohort_sizes: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.cohort_size_range is not None and self.cohort_sizes:
            raise ValueError("give cohort_size_range or cohort_sizes, not both")
        if self.cohort_size_range is not None:
            lo, hi = (int(v) for v in self.cohort_size_range)
            if not 1 <= lo <= hi:
                raise ValueError("cohort_size_range needs 1 <= smallest <= largest")
            self.cohort_size_range = (lo, hi)
        for cid, n in self.cohort_sizes.items():
            if int(n) != n or int(n) < 1:
                raise ValueError(f"cohort_sizes[{cid}] must be a positive integer")
        scales = {"narrative_length_scale": self.narrative_length_scale,
                  **{f"narrative_length_scale_by_type[{k}]": v for k, v in self.narrative_length_scale_by_type.items()}}
        for name, value in scales.items():
            if not (math.isfinite(float(value)) and float(value) > 0):
                raise ValueError(f"{name} must be a positive finite number")
        unknown = sorted(set(self.narrative_length_scale_by_type) - set(NOTE_TYPES))
        if unknown:
            raise ValueError(f"narrative_length_scale_by_type: unknown note type(s) {unknown}; "
                             f"use {sorted(NOTE_TYPES)}")

    def length_scale(self, note_type: str) -> float:
        """The requested-words scale of a note type's narrative sections."""
        return float(self.narrative_length_scale_by_type.get(note_type, self.narrative_length_scale))

    @property
    def variable_sizes(self) -> bool:
        return self.cohort_size_range is not None or bool(self.cohort_sizes)

    def cohort_sizes_for(self, cohort_ids: list[str]) -> dict[str, int]:
        """Patients per cohort. With ``cohort_size_range`` (lo, hi), the sizes are K geometrically
        spaced values from lo to hi, ``exp(log lo + k / (K - 1) * log(hi / lo))`` rounded to tens
        (lo and hi themselves at the ends), given to the cohorts in the
        order of ``sha256(f"{seed}:{id}")`` (so size is unrelated to cancer or question); with
        ``cohort_sizes``, the given sizes (every cohort needs one); else ``patients_per_cohort``."""
        ids = list(cohort_ids)
        if self.cohort_sizes:
            missing = sorted(set(ids) - set(self.cohort_sizes))
            extra = sorted(set(self.cohort_sizes) - set(ids))
            if missing or extra:
                raise ValueError(f"cohort_sizes must name exactly the run's cohorts (missing {missing}, "
                                 f"not in the run {extra})")
            return {c: int(self.cohort_sizes[c]) for c in ids}
        if self.cohort_size_range is None:
            return {c: int(self.patients_per_cohort) for c in ids}
        lo, hi = self.cohort_size_range
        k = len(ids)
        sizes = [lo if k == 1 or hi == lo else
                 (lo if i == 0 else hi if i == k - 1 else
                  max(1, int(round(math.exp(math.log(lo) + i / (k - 1) * math.log(hi / lo)) / 10.0)) * 10))
                 for i in range(k)]
        order = sorted(ids, key=lambda c: hashlib.sha256(f"{self.seed}:{c}".encode()).hexdigest())
        return {c: sizes[i] for i, c in enumerate(order)}


def code_sha256() -> str:
    """SHA-256 over this package's source files (sorted by name) and the PRO-CTCAE item copy."""
    files = sorted(PACKAGE_DIR.glob("*.py")) + [PACKAGE_DIR.parent / "pro_ctcae.py"]
    return _sources_sha256(tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files))


@lru_cache(maxsize=8)
def _sources_sha256(files: tuple) -> str:
    h = hashlib.sha256()
    for path, _mtime, _size in files:
        h.update(Path(path).name.encode() + b"\0" + Path(path).read_bytes() + b"\0")
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())


def _write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


# ---------------------------------------------------------------- one patient


class CodeBuiltError(RuntimeError):
    """A code-built section, title, or header failed a ``CODE_CHECKS`` check: a programming error."""


@dataclass
class PatientResult:
    patient_id: int
    index: int
    kept: bool
    planned_notes: int
    record: dict | None
    documented: dict | None
    notes_index: list
    qc: list
    oracle: dict
    first_checks: Counter
    final_checks: Counter
    checked_notes: int
    requests: int
    drop_reason: str = ""
    writer_family: str = ""
    history_days: int = 365
    style: str = "standard"


# Independent of the cohort-size allocation, patient state and causal program.
_STYLES = {
    "concise": (0.78, 0.18, "Use compact clinical shorthand and short problem-oriented clauses."),
    "narrative": (1.12, -0.32, "Use connected prose, spelling out clinical terms where practical."),
    "standard": (1.0, 0.0, ""),
}


def source_profile(seed: int, cohort_id: str, index: int) -> tuple[int, str]:
    """Each 30-patient block contains three ten-patient practices in seeded order."""
    u = request_seed("history", seed, cohort_id, index) / (1 << 31)
    block, slot = divmod(index // 10, len(_STYLES))
    styles = sorted(_STYLES, key=lambda name: request_seed("practice", seed, cohort_id, block, name))
    return (365 if u < 0.70 else 730 if u < 0.95 else 1825), styles[slot]


def _planned_words(plan, scale):
    # Targets describe the intended style. Writer-specific calibration only affects the prompt.
    narrative = sum(requested_words(s.target_words, scale) for s in plan.narrative_sections)
    return plan.target_words - plan.planned_narrative_words() + narrative, narrative


def render_patient(cohort: CohortSpec, index: int, cfg: GenerateConfig, writer) -> PatientResult:
    """Simulate, compose, and render one patient; keep it only when every note passes QC."""
    days, style = source_profile(cfg.seed, cohort.id, index) if cfg.vary_documentation else (365, "standard")
    scale, share_delta, direction = _STYLES[style]
    sim = simulate_patient(cohort, index, cfg.seed, history_days=days)
    family = writer.for_patient(sim.patient_id).family if hasattr(writer, "for_patient") else writer.family
    share = min(1.0, max(0.0, cfg.imported_lab_share + share_delta))
    plans = Composer(sim, cfg.seed, imported_lab_share=share).build()
    truth = truth_for(sim, cohort)
    for plan in plans:  # code-built text is fixed before any request; a failure stops generation
        if problems := code_problems(plan, truth):
            raise CodeBuiltError(f"{cohort.id} patient {index} note {plan.index + 1} ({plan.note_type}): "
                                 + "; ".join(message for _check, message in problems))
    state = PromptState(patient_header(sim), [])
    previous: dict = {}
    previous_day = None
    rendered: list = []
    qc_rows: list = []
    first_fail: Counter = Counter()
    final_fail: Counter = Counter()
    checked = 0
    requests = 0
    drop_reason = ""
    for plan in plans:
        narr = plan.narrative_sections
        attempts = []
        passed = False
        sections: dict = {}
        if not narr:
            result = check_note(plan, "", truth)
            passed = result.passed
            sections = result.sections or {}
            attempts.append({"attempt": 0, "repair": 0, "failed": [c for c, ok in result.checks.items() if not ok],
                             "problems": [m for _c, m in result.problems]})
            first = final = result
        else:
            first = final = None
            base = build_messages(state, plan, previous.get(plan.family), previous_day,
                                  length_scale=scale * cfg.length_scale(plan.note_type))
            if direction and not any(section.voice == "patient" for section in narr):
                base[-1]["content"] += "\nStyle for clinician prose only, subject to all fact and format rules: " + direction
            for attempt in range(1 + cfg.max_restarts):
                messages = base
                for repair in range(1 + cfg.max_repairs):
                    seed = request_seed(cfg.seed, sim.patient_id, plan.index, attempt, repair)
                    raw = writer.complete(WriterRequest(messages, seed, route=sim.patient_id, plan=plan))
                    requests += 1
                    result = check_note(plan, raw, truth)
                    first = first or result
                    final = result
                    failed = [c for c, ok in result.checks.items() if not ok]
                    attempts.append({"attempt": attempt, "repair": repair, "failed": failed,
                                     "completion_tokens": getattr(raw, "completion_tokens", None),
                                     "problems": [m for _c, m in result.problems]})
                    if result.passed:
                        passed = True
                        sections = result.sections
                        break
                    messages = repair_messages(messages, raw, [m for _c, m in result.problems])
                if passed:
                    break
        checked += 1
        for c, ok in first.checks.items():
            if not ok:
                first_fail[c] += 1
        for c, ok in final.checks.items():
            if not ok:
                final_fail[c] += 1
        qc_rows.append({"patient_id": sim.patient_id, "note_index": plan.index, "day_from_index": plan.day,
                        "note_type": plan.note_type, "subtype": plan.subtype, "passed": passed,
                        "attempts": attempts})
        if not passed:
            drop_reason = f"note {plan.index + 1} ({plan.note_type}) failed QC after repairs"
            break
        text = plan.render(sections)
        rendered.append((plan, text, sections))
        if narr:
            previous[plan.family] = [(s.title, sections[s.key]) for s in narr]
        state.timeline.append(timeline_entry(plan, previous_day))
        previous_day = plan.day

    kept = len(rendered) == len(plans)
    notes_index = []
    by_index = {p.index: (text, secs) for p, text, secs in rendered}
    attempts_by_index = {r["note_index"]: r for r in qc_rows}
    for plan in plans:
        text, secs = by_index.get(plan.index, (None, None))
        narrative_words = sum(words(secs[s.key]) for s in plan.narrative_sections) if secs is not None else None
        copied = sum(words(s.block()) for s in plan.sections if s.source == COPIED)
        imported = sum(words(s.block()) for s in plan.sections if s.source == IMPORTED)
        qc_row = attempts_by_index.get(plan.index)
        planned, narrative = _planned_words(plan, scale)
        notes_index.append({
            "patient_id": sim.patient_id, "note_index": plan.index, "day_from_index": plan.day,
            "note_type": plan.note_type, "subtype": plan.subtype, "family": plan.family,
            "planned_words": planned, "planned_narrative_words": narrative,
            "code_words": plan.code_words(), "copied_words": copied, "imported_words": imported,
            "rendered_words": words(text) if text is not None else None,
            "narrative_words": narrative_words,
            "narrative_sections": len(plan.narrative_sections),
            "copied_sections": sum(1 for s in plan.sections if s.source == COPIED),
            "imported_sections": sum(1 for s in plan.sections if s.source == IMPORTED),
            "requests": sum(1 for a in qc_row["attempts"]) if qc_row and plan.narrative_sections else 0,
            "passed": bool(qc_row and qc_row["passed"]), "patient_kept": kept,
        })
    record = documented = None
    if kept:
        record = build_record(sim, [(p.day, text) for p, text, _ in rendered])
        documented = documented_row(record, sim.static, notes_meta(plans), sim.features)
    return PatientResult(
        patient_id=sim.patient_id, index=index, kept=kept, planned_notes=len(plans), record=record,
        documented=documented, notes_index=notes_index, qc=qc_rows, oracle=oracle_row(sim),
        first_checks=first_fail, final_checks=final_fail, checked_notes=checked, requests=requests,
        drop_reason=drop_reason, writer_family=family, history_days=days, style=style,
    )


def oracle_row(sim) -> dict:
    """Latent truth and partially documented history of one patient (``true_*`` columns)."""
    lt = sim.latent
    st = sim.static
    row = {"patient_id": sim.patient_id}
    for name in ("burden", "frailty", "access", "renal_reserve", "marrow_reserve", "portal_engagement",
                 "pro_engagement", "course_slope", "course_dip", "weight_loss_rate", "bmi", "weight_loss_pct_6mo"):
        row[f"true_{name}"] = float(getattr(lt, name))
    for name in ("hepatic_involvement", "marrow_involvement", "early_diagnosis", "onset_day", "pro_enrolled",
                 "pro_home"):
        row[f"true_{name}"] = int(getattr(lt, name))
    row["true_pro_dropout_day"] = None if lt.pro_dropout_day is None else int(lt.pro_dropout_day)
    for s in SYMPTOMS:
        row[f"true_symptom_base_{s}"] = float(lt.symptom_base[s])
        row[f"true_symptom_load_{s}"] = float(lt.symptom_load[s])
    for k in sorted(lt.mcar):
        row[f"true_mcar_{k}"] = float(lt.mcar[k])
    row["true_diagnosis_day"] = int(sim.diagnosis_day)
    row["true_consult_day"] = int(sim.consult_day)
    row["true_smoking"] = st.smoking
    row["true_pack_years"] = int(st.pack_years)
    row["true_alcohol"] = st.alcohol
    for k in sorted(st.documentation):
        row[f"true_documented_{k}"] = int(bool(st.documentation[k]))
    row["true_background_conditions"] = ";".join(st.background)
    return row


# ---------------------------------------------------------------- shards and the run


def _shards(cfg: GenerateConfig, size: int) -> list[tuple[int, int]]:
    """Patient index ranges of one cohort's shards (a cohort of ``size`` patients holds indices
    0..size-1, so a larger cohort of the same question extends a smaller one)."""
    return [(start, min(size, start + cfg.shard_size)) for start in range(0, size, cfg.shard_size)]


def _shard_files(cohort_dir: Path, oracle_dir: Path, k: int) -> dict:
    name = f"part-{k:05d}"
    return {
        "records": cohort_dir / "records" / f"{name}.parquet",
        "documented": cohort_dir / "documented" / f"{name}.parquet",
        "notes_index": cohort_dir / "notes_index" / f"{name}.parquet",
        "qc": cohort_dir / "qc" / f"{name}.jsonl",
        "oracle": oracle_dir / f"{name}.parquet",
        "done": cohort_dir / "done" / f"{name}.json",
    }


def _shard_done(files: dict, root: Path) -> bool:
    if not files["done"].exists():
        return False
    try:
        marker = json.loads(files["done"].read_text())
        return all((root / rel).exists() and file_sha256(root / rel) == digest
                   for rel, digest in marker["files"].items())
    except (OSError, ValueError, KeyError):
        return False


def _write_shard(cohort: CohortSpec, k: int, results: list[PatientResult], files: dict, root: Path) -> None:
    kept = [r for r in results if r.kept]
    feature_columns = [f.column for f in cohort.features]
    _write_parquet(files["records"], records_table([r.record for r in kept]))
    frame = documented_frame([r.documented for r in kept], feature_columns)
    _write_parquet(files["documented"], pa.Table.from_pandas(frame, preserve_index=False))
    _write_parquet(files["notes_index"], pa.Table.from_pylist([n for r in results for n in r.notes_index],
                                                              schema=_NOTES_INDEX_SCHEMA))
    _write_bytes(files["qc"], "".join(json.dumps(q, sort_keys=True) + "\n" for r in results for q in r.qc).encode())
    _write_parquet(files["oracle"], pa.Table.from_pylist([r.oracle for r in results]))
    summary = {
        "patients": len(results), "kept": len(kept),
        "planned_notes": {str(r.patient_id): r.planned_notes for r in results},
        "kept_ids": [r.patient_id for r in kept],
        "source": {str(r.patient_id): [r.writer_family, r.history_days, r.style] for r in results},
        "drop_reasons": {str(r.patient_id): r.drop_reason for r in results if not r.kept},
        "checked_notes": sum(r.checked_notes for r in results),
        "requests": sum(r.requests for r in results),
        "first_response_failures": dict(sorted(sum((r.first_checks for r in results), Counter()).items())),
        "final_failures": dict(sorted(sum((r.final_checks for r in results), Counter()).items())),
    }
    marker = {"cohort": cohort.id, "shard": k, "summary": summary, "files": {
        str(files[key].relative_to(root)): file_sha256(files[key])
        for key in ("records", "documented", "notes_index", "qc", "oracle")}}
    _write_json(files["done"], marker)


_NOTES_INDEX_SCHEMA = pa.schema([
    ("patient_id", pa.int64()), ("note_index", pa.int32()), ("day_from_index", pa.int32()),
    ("note_type", pa.string()), ("subtype", pa.string()), ("family", pa.string()),
    ("planned_words", pa.int32()), ("planned_narrative_words", pa.int32()), ("code_words", pa.int32()),
    ("copied_words", pa.int32()), ("imported_words", pa.int32()), ("rendered_words", pa.int32()),
    ("narrative_words", pa.int32()), ("narrative_sections", pa.int16()), ("copied_sections", pa.int16()),
    ("imported_sections", pa.int16()), ("requests", pa.int16()), ("passed", pa.bool_()),
    ("patient_kept", pa.bool_()),
])


@lru_cache(maxsize=8)
def _bank_sha256(path: str, mtime_ns: int, size: int) -> str:
    return file_sha256(Path(path))


def bank_sha256(path: Path | None) -> str:
    from ..study_designs import DEFAULT_BANK

    p = Path(path or DEFAULT_BANK).resolve()
    st = p.stat()
    return _bank_sha256(str(p), st.st_mtime_ns, st.st_size)


def run_identity(cfg: GenerateConfig, cohorts: list[CohortSpec], writer) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "contract_version": CONTRACT_VERSION, "prompt_version": PROMPT_VERSION,
        "code_sha256": code_sha256(), "seed": cfg.seed, "cohorts": [c.id for c in cohorts],
        "patients_per_cohort": cfg.patients_per_cohort, "shard_size": cfg.shard_size,
        # Recorded only when sizes vary, so fixed-size runs keep their identity.
        **({"cohort_size_range": list(cfg.cohort_size_range) if cfg.cohort_size_range else None,
            "cohort_sizes": cfg.cohort_sizes_for([c.id for c in cohorts])} if cfg.variable_sizes else {}),
        "imported_lab_share": cfg.imported_lab_share, "feature_count": cfg.feature_count,
        "vary_documentation": cfg.vary_documentation,
        "narrative_length_scale": cfg.narrative_length_scale,
        "narrative_length_scale_by_type": {k: float(v) for k, v in sorted(cfg.narrative_length_scale_by_type.items())},
        "max_repairs": cfg.max_repairs, "max_restarts": cfg.max_restarts,
        "writer": writer.identity(), "writer_settings": writer.effective_settings(),
        "design_bank_sha256": bank_sha256(cfg.bank_path),
    }


def cohort_oracle(cohort: CohortSpec) -> dict:
    return {"cohort": cohort.id, "feature_loadings": {
        f.column: feature_loading(cohort.id, f.name) for f in cohort.features}}


def _render_shards(cfg, writer, pending, workers, log):
    out = Path(cfg.output)
    sharded = hasattr(writer, "shard")  # a CachedWriter: one cache file per shard
    # Refill on patient completions. A few long charts in each shard can
    # otherwise leave most workers idle until an entire shard finishes.
    # Keep only a small backlog of runnable patients and independently bound
    # the open shards (each retains its cache and completed charts until flush).
    refill = workers + math.ceil(workers / 4)
    max_open_shards = 2 + math.ceil(8 * workers / cfg.shard_size)
    queue, active = {}, {}
    pending = iter(pending)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                while len(active) < refill and len(queue) < max_open_shards:
                    shard = next(pending, None)
                    if shard is None:
                        break
                    c, k, lo, hi, files = shard
                    key = (c.id, k)
                    view = writer.shard(f"{c.id}/part-{k:05d}") if sharded else writer
                    futures = [pool.submit(render_patient, c, i, cfg, view) for i in range(lo, hi)]
                    queue[key] = (c, files, view, futures)
                    active.update(dict.fromkeys(futures, key))
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    key = active.pop(future)
                    future.result()  # surface exceptions as soon as a worker fails
                    c, files, view, futures = queue[key]
                    if any(f in active for f in futures):
                        continue
                    results = [f.result() for f in futures]  # preserve patient order in the shard
                    if view is not writer:
                        view.close()
                    del queue[key]
                    _write_shard(c, key[1], results, files, out)
                    log(f"{c.id} shard {key[1]}: kept {sum(r.kept for r in results)}/{len(results)}")
    finally:
        for _, _, view, _ in queue.values():
            if view is not writer:
                view.close()


def _claim_shards(shards, cursor):
    # Only the index is shared. A process owns the whole shard and its cache
    # from the first patient through the atomic completion marker.
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index >= len(shards):
                return
            cursor.value += 1
        yield shards[index]


def _render_process(cfg, backend, cache_dir, shards, cursor, workers, pipe):
    with pipe:
        writer = CachedWriter(backend, cache_dir)
        _render_shards(cfg, writer, _claim_shards(shards, cursor), workers, pipe.send)
        pipe.send((writer.hits, writer.misses))


def _parallel_render(cfg, writer, pending, processes, log):
    # Spawn fresh interpreters so Python chart composition and QC can run
    # simultaneously. The coordinator alone handles verification and the manifest.
    if not isinstance(writer, CachedWriter):
        raise TypeError("multiple rendering processes require a CachedWriter")
    ctx = multiprocessing.get_context("spawn")
    cursor = ctx.Value("q", 0)
    base, extra = divmod(cfg.workers, processes)
    children = {}
    try:
        for rank in range(processes):
            receive, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_render_process, args=(
                cfg, writer.writer, writer.cache_dir, pending, cursor, base + (rank < extra), send))
            try:
                proc.start()
            except BaseException:
                receive.close()
                raise
            finally:
                send.close()
            children[receive] = proc
        while children:
            for pipe in wait_for_pipes(children):
                proc = children[pipe]
                try:
                    message = pipe.recv()
                except EOFError as exc:
                    proc.join()
                    raise RuntimeError(f"chart renderer {proc.pid} exited early ({proc.exitcode})") from exc
                if isinstance(message, str):
                    log(message)
                    continue
                proc.join()
                if proc.exitcode:
                    raise RuntimeError(f"chart renderer {proc.pid} failed ({proc.exitcode})")
                hits, misses = message
                writer.hits += hits
                writer.misses += misses
                pipe.close()
                del children[pipe]
    finally:
        for proc in children.values():
            if proc.is_alive():
                proc.terminate()
        for pipe, proc in children.items():
            proc.join()
            pipe.close()


def generate(cfg: GenerateConfig, writer, log=print, *, processes: int = 1) -> dict:
    """Generate (or resume) a corpus; returns the manifest."""
    if not 1 <= processes <= max(1, cfg.workers):
        raise ValueError("processes must be positive and cannot exceed workers")
    out = Path(cfg.output)
    cohorts = build_cohorts(question_ids=cfg.question_ids, limit=cfg.limit, feature_count=cfg.feature_count,
                            bank_path=cfg.bank_path)
    if cfg.shard_size < 1 or cfg.patients_per_cohort < 1:
        raise ValueError("--shard-size and --patients-per-cohort must be positive")
    sizes = cfg.cohort_sizes_for([c.id for c in cohorts])
    identity = run_identity(cfg, cohorts, writer)
    run_path = out / "run.json"
    if run_path.exists():
        existing = json.loads(run_path.read_text())
        if existing != identity:
            diff = sorted(k for k in set(existing) | set(identity) if existing.get(k) != identity.get(k))
            raise SystemExit(f"{out} holds a run with a different identity ({', '.join(diff)}); "
                             "resume needs the same settings, code, and writer, or use a new --output")
    else:
        _write_json(run_path, identity)
    for cohort in cohorts:
        _write_json(out / "cohorts" / cohort.id / "cohort.json", cohort.describe())
        _write_json(out / "oracle" / cohort.id / "cohort_oracle.json", cohort_oracle(cohort))
    shards = []
    for cohort in cohorts:
        for k, (lo, hi) in enumerate(_shards(cfg, sizes[cohort.id])):
            files = _shard_files(out / "cohorts" / cohort.id, out / "oracle" / cohort.id, k)
            shards.append((cohort, k, lo, hi, files))
    n_shards = len(shards)
    if processes > 1:
        with ThreadPoolExecutor(max_workers=min(8, processes * 2)) as pool:
            verified = pool.map(lambda shard: _shard_done(shard[-1], out), shards)
            pending = [shard for shard, done in zip(shards, verified, strict=True) if not done]
    else:
        pending = [shard for shard in shards if not _shard_done(shard[-1], out)]
    log(f"{len(cohorts)} cohorts, {sum(sizes.values())} patients in {n_shards} shards; {len(pending)} shards to render")
    processes = min(processes, len(pending))
    if processes > 1:
        _parallel_render(cfg, writer, pending, processes, log)
    elif pending:
        _render_shards(cfg, writer, pending, max(1, cfg.workers), log)
    manifest = build_manifest(out, cfg, cohorts, identity)
    if not manifest["drop_rule"]["met"]:
        # Fail closed: no manifest.json (readers need it), the report beside the shards for diagnosis.
        (out / "manifest.json").unlink(missing_ok=True)
        _write_json(out / "drop_report.json", manifest)
        broken = {c: v["drop_fraction"] for c, v in manifest["drop_rule"]["cohorts"].items() if not v["met"]}
        raise SystemExit(f"QC dropped more than {MAX_DROP_FRACTION:.0%} of the rendered patients of "
                         f"{len(broken)} cohort(s) ({broken}); no manifest written, see {out / 'drop_report.json'}")
    (out / "drop_report.json").unlink(missing_ok=True)
    _write_json(out / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------- manifest


def build_manifest(out: Path, cfg: GenerateConfig, cohorts: list[CohortSpec], identity: dict) -> dict:
    notes_rendered, notes_planned, patients_kept, patients_planned = NoteStats(), NoteStats(), [], []
    first_fail: Counter = Counter()
    final_fail: Counter = Counter()
    checked = requests = 0
    buckets: dict = defaultdict(lambda: [0, 0])
    cohort_rows = []
    files: dict = {}
    oracle_files: dict = {}
    drop_reasons: Counter = Counter()
    drop_cohorts: dict = {}
    source_counts = {k: defaultdict(Counter) for k in ("writer", "history_days", "style")}
    sizes = cfg.cohort_sizes_for([c.id for c in cohorts])
    for cohort in cohorts:
        cdir = out / "cohorts" / cohort.id
        kept_c = planned_c = 0
        for k, _ in enumerate(_shards(cfg, sizes[cohort.id])):
            sf = _shard_files(cdir, out / "oracle" / cohort.id, k)
            marker = json.loads(sf["done"].read_text())
            s = marker["summary"]
            kept_ids = set(s["kept_ids"])
            for pid, n in s["planned_notes"].items():
                for dimension, value in zip(source_counts, s["source"][pid], strict=True):
                    stats = source_counts[dimension][str(value)]
                    stats["planned"] += 1
                    stats["kept"] += int(int(pid) in kept_ids)
                b = buckets[bucket_label(n)]
                b[0] += 1
                b[1] += int(int(pid) in kept_ids)
            for reason in s["drop_reasons"].values():
                drop_reasons[reason.split(" failed")[0].split(" (")[-1].rstrip(")")] += 1
            first_fail.update(s["first_response_failures"])
            final_fail.update(s["final_failures"])
            checked += s["checked_notes"]
            requests += s["requests"]
            kept_c += s["kept"]
            planned_c += s["patients"]
            index = pq.read_table(sf["notes_index"]).to_pylist()
            for n in index:
                notes_planned.append({"patient_id": n["patient_id"], "note_type": n["note_type"],
                                      "words": n["planned_words"], "narrative_words": n["planned_narrative_words"]})
                if n["patient_kept"]:
                    notes_rendered.append({"patient_id": n["patient_id"], "note_type": n["note_type"],
                                           "words": n["rendered_words"], "narrative_words": n["narrative_words"],
                                           "copied_words": n["copied_words"], "imported_words": n["imported_words"]})
            for pid in s["planned_notes"]:
                patients_planned.append({"patient_id": int(pid), "cohort": cohort.id})
                if int(pid) in kept_ids:
                    patients_kept.append({"patient_id": int(pid), "cohort": cohort.id})
            for rel, digest in marker["files"].items():
                (oracle_files if rel.startswith("oracle/") else files)[rel] = digest
        cohort_json = cdir / "cohort.json"
        files[str(cohort_json.relative_to(out))] = file_sha256(cohort_json)
        oracle_json = out / "oracle" / cohort.id / "cohort_oracle.json"
        oracle_files[str(oracle_json.relative_to(out))] = file_sha256(oracle_json)
        drop_fraction = round(1 - kept_c / planned_c, 4) if planned_c else 0.0
        drop_cohorts[cohort.id] = {"patients": planned_c, "dropped": planned_c - kept_c,
                                   "drop_fraction": drop_fraction,
                                   "met": planned_c - kept_c <= MAX_DROP_FRACTION * planned_c}
        cohort_rows.append({"cohort": cohort.id, "cancer": cohort.question["cancer"],
                            "icd10cm": cohort.question["icd10cm"], "patients": planned_c, "kept": kept_c,
                            "disease_features": [f.column for f in cohort.features]})
    rendered_prof = profile(notes_rendered, patients_kept)
    planned_prof = profile(notes_planned, patients_planned)
    total = notes_rendered.total_words or 1
    composition = {
        "narrative": round(notes_rendered.total_narrative / total, 4),
        "copied": round(notes_rendered.copied / total, 4),
        "imported_and_headers": round(1 - (notes_rendered.copied + notes_rendered.total_narrative) / total, 4),
    }

    def rates(fails: Counter) -> dict:
        return {c: (round(1 - fails.get(c, 0) / checked, 4) if checked else None) for c in CHECKS}

    kept_by_bucket = {}
    for lo, hi in KEPT_BUCKETS:
        label = f"{lo}-{hi}" if hi is not None else f"{lo}+"
        n, k = buckets.get(label, [0, 0])
        kept_by_bucket[label] = {"patients": n, "kept": k, "kept_fraction": round(k / n, 4) if n else None}
    n_planned = len(patients_planned)
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "prompt_version": identity["prompt_version"],
        "code_sha256": identity["code_sha256"],
        "design_bank_sha256": identity["design_bank_sha256"],
        "seed": cfg.seed,
        "writer": identity["writer"],
        "writer_settings": identity["writer_settings"],
        "settings": {k: identity[k] for k in ("patients_per_cohort", "cohort_size_range", "cohort_sizes",
                                              "shard_size", "imported_lab_share", "vary_documentation",
                                              "feature_count", "narrative_length_scale",
                                              "narrative_length_scale_by_type", "max_repairs", "max_restarts")
                     if k in identity},
        "cohorts": cohort_rows,
        "counts": {"cohorts": len(cohorts), "patients_planned": n_planned, "patients_kept": len(patients_kept),
                   "kept_fraction": round(len(patients_kept) / n_planned, 4) if n_planned else None,
                   "notes_checked": checked, "notes_kept": len(notes_rendered), "writer_requests": requests,
                   "drops_by_note_type": dict(sorted(drop_reasons.items()))},
        "measurement": {
            "source_counts": source_counts,
            "rendered": rendered_prof,
            "planned": planned_prof,
            "composition_share_of_words": composition,
            "qc_pass_rate_first_response": rates(first_fail),
            "qc_pass_rate_final": rates(final_fail),
            "kept_fraction_by_planned_notes": kept_by_bucket,
        },
        "drop_rule": {
            "max_drop_fraction": MAX_DROP_FRACTION,
            "drop_fraction": round(1 - len(patients_kept) / n_planned, 4) if n_planned else 0.0,
            "met": all(c["met"] for c in drop_cohorts.values()),
            "cohorts": drop_cohorts,
            "kept_fraction_by_planned_notes": kept_by_bucket,
        },
        "files": dict(sorted(files.items())),
        "oracle_files": dict(sorted(oracle_files.items())),
    }


def plan_profile(question_ids=None, limit=None, patients_per_cohort: int = 200, seed: int = 20261211,
                 imported_lab_share: float = 0.75, feature_count: int = 8, bank_path=None,
                 vary_documentation: bool = False) -> tuple[dict, dict]:
    """Simulate and compose without rendering: the planned profile and the event rates."""
    cohorts = build_cohorts(question_ids=question_ids, limit=limit, feature_count=feature_count, bank_path=bank_path)
    notes, patients = [], []
    phone_pre, phone_post = [], []
    for cohort in cohorts:
        for i in range(patients_per_cohort):
            days, style = source_profile(seed, cohort.id, i) if vary_documentation else (365, "standard")
            sim = simulate_patient(cohort, i, seed, history_days=days)
            share = min(1.0, max(0.0, imported_lab_share + _STYLES[style][1]))
            plans = Composer(sim, seed, imported_lab_share=share).build()
            patients.append({"patient_id": sim.patient_id, "cohort": cohort.id})
            for p in plans:
                planned, narrative = _planned_words(p, _STYLES[style][0])
                notes.append({"patient_id": sim.patient_id, "note_type": p.note_type, "words": planned,
                              "narrative_words": narrative})
            d = sim.diagnosis_day
            pre_days = d - sim.window_start
            post_days = -1 - d + 1
            calls = [p.day for p in plans if p.note_type == "phone_portal"]
            if pre_days > 0:
                phone_pre.append(30 * sum(1 for c in calls if c < d) / pre_days)
            phone_post.append(30 * sum(1 for c in calls if c >= d) / post_days)
    from .stats import quantiles

    rates = {"phone_per_30d_before_diagnosis": quantiles(phone_pre),
             "phone_per_30d_after_diagnosis": quantiles(phone_post),
             "cohorts": [c.id for c in cohorts]}
    return profile(notes, patients), rates


__all__ = ["GenerateConfig", "build_manifest", "code_sha256", "generate", "plan_profile", "render_patient"]
