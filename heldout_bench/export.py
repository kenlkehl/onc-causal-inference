"""Corpus generation and export (spec sections 7 and 8).

``generate_corpus`` samples a ``longitudinal`` corpus's patients in blocks,
renders their notes (topping up from the next block when QC drops too many),
splits the kept patients into query rows and a context pool, fits and samples
every draw, and writes the input files (patients, question, episodes,
context-pool labels, a counts-only corpus summary) and the oracle files (truths
per draw, mechanism metadata, the covariate table, and the ``notes_only`` table
of the same patients). ``derive_partial_modality_corpora`` then derives the
``notes_only``, ``longitudinal_no_pros``, and ``pros_only`` corpora from it at
no LLM cost. ``finalize_arm`` writes the arm manifest with every input file's
SHA-256 and size.

Test arms keep their oracle, render cache, QC details, and seed entropy under
the sealed root, and their input directory carries a ``SEALED`` marker.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from heldout_bench import registry
from heldout_bench.contexts import CONTEXTS
from heldout_bench.documentation import VERSION as DOCUMENTATION_VERSION
from heldout_bench.mechanisms import build_draw, corpus_regimes
from heldout_bench.projection import identified_ite
from heldout_bench.render import RenderSettings, RenderedPatient, render_corpus
from heldout_bench.scaffold import NotePlan, build_plan
from heldout_bench.schema import (
    EXPORT_SCHEMA,
    FORBIDDEN_INPUT_PREFIXES,
    INPUT_COLUMNS,
    LABEL_COLUMNS,
    NOTE_SEPARATOR,
    SEALED_MARKER,
)
from heldout_bench.modalities import RecordWorld, notes_only_table, sample_records, modality_columns
from heldout_bench.transport import ChatClient

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
SPEC_PATH = REPO_ROOT / "docs" / "design_notes" / "heldout_benchmark_spec_2026-12-09.md"
FREEZE_PATH = PACKAGE_DIR / "FREEZE.json"
DEFAULT_INPUT_ROOT = REPO_ROOT / "artifacts" / "heldout_2026-12-09"
ORACLE_DIR = "heldout_2026-12-09"
#: Fewest blocks a corpus may sample before it stops short (``max_blocks``).
MIN_MAX_BLOCKS = 8
#: Spare blocks beyond those a corpus needs at the largest allowed drop fraction (``max_blocks``).
SPARE_BLOCKS = 2
BLOCK_STRIDE = 100_000
MAX_DROP_FRACTION = 0.10
#: Planned-note buckets for the drop diagnostics (``qc_detail.json`` ``by_planned_notes``).
NOTE_COUNT_BUCKETS = ((1, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, None))
#: The ``notes_only`` table of a ``longitudinal`` corpus's patients (oracle side, read when deriving).
NOTES_ONLY_WORLD = "notes_only_world.parquet"


class ExportError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Hashes and freeze
# --------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_tree_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(sha256_bytes(path.read_bytes()).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def spec_sha256() -> str:
    return sha256_bytes(SPEC_PATH.read_bytes())


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_freeze() -> dict[str, Any]:
    record = {"spec_sha256": spec_sha256(), "code_sha256": code_tree_sha256(), "commit": git_head(),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FREEZE_PATH.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def verify_freeze() -> dict[str, Any]:
    if not FREEZE_PATH.is_file():
        raise ExportError("no heldout_bench/FREEZE.json: run `python -m heldout_bench.cli freeze` after the "
                          "spec is approved")
    record = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    if record.get("spec_sha256") != spec_sha256():
        raise ExportError("the spec changed since the freeze")
    if record.get("code_sha256") != code_tree_sha256():
        raise ExportError("heldout_bench code changed since the freeze")
    return record


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmPaths:
    arm: str
    input_dir: Path
    oracle_dir: Path
    cache_dir: Path
    sealed_root: Path | None

    def corpus_input(self, generator: str, corpus: str) -> Path:
        return self.input_dir / generator / corpus

    def corpus_oracle(self, generator: str, corpus: str) -> Path:
        return self.oracle_dir / generator / corpus / "oracle"

    def corpus_cache(self, generator: str, corpus: str) -> Path:
        return self.cache_dir / generator / corpus

    @property
    def request_cache(self) -> Path:
        return self.cache_dir / "requests"


def check_sealed_root(sealed_root: str | Path | None) -> Path:
    if sealed_root is None:
        raise ExportError("test arms need the sealed root ($OCI_HELDOUT_ORACLE_ROOT or --sealed-root)")
    root = Path(sealed_root).resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise ExportError("the sealed root must be outside the repository")
    if not (root / SEALED_MARKER).is_file():
        raise ExportError(f"{root} has no {SEALED_MARKER} marker")
    return root


def arm_paths(arm: str, input_root: str | Path | None = None,
              sealed_root: str | Path | None = None) -> ArmPaths:
    inputs = Path(input_root) if input_root else DEFAULT_INPUT_ROOT
    if arm in registry.SEALED_ARMS:
        root = check_sealed_root(sealed_root)
        base = root / ORACLE_DIR
        return ArmPaths(arm, inputs / arm, base / arm, base / "cache" / arm, root)
    return ArmPaths(arm, inputs / arm, inputs / arm, inputs / "cache" / arm, None)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, default=_json_default) + "\n").encode("utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)}")


def _parquet_bytes(table: pa.Table) -> bytes:
    sink = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


# --------------------------------------------------------------------------
# Patient tables
# --------------------------------------------------------------------------

_CLOCK = [("day_from_index", pa.int32()), ("delta_years", pa.float64())]


def _events(*fields: tuple[str, pa.DataType]) -> pa.DataType:
    return pa.list_(pa.struct([*_CLOCK, *fields]))


PATIENT_SCHEMA = pa.schema([
    ("patient_id", pa.string()),
    ("clinical_text", pa.string()),
    ("notes", _events(("text", pa.string()))),
    ("labs", _events(("panel", pa.string()), ("results", pa.list_(pa.struct(
        [("component", pa.string()), ("value", pa.float64()), ("unit", pa.string())]))))),
    ("encounters", _events(("setting", pa.string()), ("icd10cm", pa.list_(pa.string())),
                           ("cpt", pa.list_(pa.string())))),
    ("vitals", _events(("weight_kg", pa.float64()), ("temperature_c", pa.float64()),
                       *((name, pa.int16()) for name in ("systolic_mmhg", "diastolic_mmhg", "pulse_bpm",
                                                         "respirations_per_min", "spo2_pct")))),
    ("pros", _events(("instrument", pa.string()), ("recall_days", pa.int8()), ("responses", pa.list_(pa.struct(
        [("symptom", pa.string()), ("attribute", pa.string()), ("score", pa.int8())]))))),
])
assert tuple(PATIENT_SCHEMA.names) == INPUT_COLUMNS


def note_events(plan: NotePlan, texts: list[str]) -> list[dict[str, Any]]:
    # Rendering keeps a patient only when every planned note passed QC; a partial set of notes
    # would make the stored note-cadence features disagree with the delivered notes.
    if len(texts) != len(plan.notes):
        raise ExportError(f"{plan.patient_id}: {len(texts)} rendered notes for {len(plan.notes)} planned notes")
    events = []
    previous = None
    for note, text in zip(plan.notes, texts):
        events.append({"day_from_index": note.day,
                       "delta_years": None if previous is None else (note.day - previous) / 365.25,
                       "text": text})
        previous = note.day
    return events


def patient_row(plan: NotePlan, texts: list[str], structured: dict[str, list[dict[str, Any]]] | None) -> dict[str, Any]:
    structured = structured or {"labs": [], "encounters": [], "vitals": [], "pros": []}
    return {"patient_id": plan.patient_id, "clinical_text": NOTE_SEPARATOR.join(texts),
            "notes": note_events(plan, texts), **structured}


def check_input_frame(columns: list[str]) -> None:
    bad = [c for c in columns if c not in INPUT_COLUMNS or c.lower().startswith(FORBIDDEN_INPUT_PREFIXES)]
    if bad:
        raise ExportError(f"input columns outside the allow-list: {bad}")


# --------------------------------------------------------------------------
# Corpus generation
# --------------------------------------------------------------------------


@dataclass
class CorpusInputs:
    """Kept patients of a corpus (table rows, plans, rendered texts, modality columns)."""

    table: pd.DataFrame
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    qc_detail: dict[str, Any]
    #: The same patients' ``notes_only`` table (``longitudinal`` corpora).
    notes_table: pd.DataFrame | None = None


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {"median": float(np.median(arr)), "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)), "p99": float(np.percentile(arr, 99))}


def word_summary(per_patient: list[list[tuple[str, int, int]]]) -> dict[str, Any]:
    """Words per note and per patient, and the writer's share, from kept patients' note words."""

    by_type: dict[str, list[tuple[int, int]]] = {}
    for notes in per_patient:
        for note_type, words, narrative in notes:
            by_type.setdefault(note_type, []).append((words, narrative))
    types = {}
    for note_type, rows in sorted(by_type.items()):
        total = sum(w for w, _ in rows)
        types[note_type] = {"notes": len(rows), **_quantiles([w for w, _ in rows]),
                            "llm_share": (sum(n for _, n in rows) / total) if total else 0.0}
    words = sum(w for notes in per_patient for _, w, _ in notes)
    narrative = sum(n for notes in per_patient for _, _, n in notes)
    return {"notes_per_patient": _quantiles([len(notes) for notes in per_patient]),
            "words_per_patient": _quantiles([sum(w for _, w, _ in notes) for notes in per_patient]),
            "llm_share": narrative / words if words else 0.0, "by_note_type": types}


def patient_id(entropy: int, arm: str, generator: str, corpus: str, block: int, index: int) -> str:
    raw = f"{entropy}:{arm}:{generator}:{corpus}:{block}:{index}".encode()
    return "p" + hashlib.sha256(raw).hexdigest()[:15]


def _render_seed(entropy: int, arm: str, generator: str, corpus_index: int, draw: int) -> int:
    seq = registry.seed_sequence(entropy, arm, generator, corpus_index, "render", draw)
    return int(seq.generate_state(1)[0])


def delivered_note_days(world: RecordWorld, i: int) -> list[int]:
    """Days of every note patient ``i`` of a sampled world is planned to deliver."""

    return world.patients[i].delivered_note_days()


def note_count_bucket(count: int) -> str:
    for lo, hi in NOTE_COUNT_BUCKETS:
        if count >= lo and (hi is None or count <= hi):
            return f"{lo}+" if hi is None else f"{lo}-{hi}"
    return "0"


def max_blocks(needed: int, block_size: int) -> int:
    """Blocks a corpus may sample: enough for ``needed`` kept patients if QC drops ``MAX_DROP_FRACTION`` of
    every block, plus ``SPARE_BLOCKS``, and at least ``MIN_MAX_BLOCKS``. Block seeds and patient IDs are
    distinct while ``block_size < BLOCK_STRIDE``."""

    if block_size >= BLOCK_STRIDE:
        raise ExportError(f"block size {block_size} must stay below the block stride {BLOCK_STRIDE}")
    per_block = max(1, int(block_size * (1.0 - MAX_DROP_FRACTION)))
    return max(MIN_MAX_BLOCKS, -(-int(needed) // per_block) + SPARE_BLOCKS)


def _read_completed(path: Path) -> dict[str, Any]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("documentation_version") != DOCUMENTATION_VERSION:
        raise ExportError(f"{path} uses a different documentation process. Use a separate input root.")
    return summary


def render_kept_patients(
    arm: str,
    generator: str,
    corpus_index: int,
    context_key: str,
    corpus: str,
    *,
    entropy: int,
    client: ChatClient,
    settings: RenderSettings,
    needed: int,
    block_size: int,
    progress: Callable[[str], None] | None = None,
) -> CorpusInputs:
    tables, rows = [], []
    rendered_total = kept_total = 0
    stats = {"requests": 0, "repairs": 0, "restarts": 0, "cached": 0, "truncated": 0, "reasoning_dropped": 0,
             "reasoning_rejected": 0,
             "prompt_tokens": 0, "completion_tokens": 0, "checked_facts": 0, "first_attempt_failed": 0, "notes": 0,
             "planned_notes": 0}
    failures: dict[str, int] = {}
    repair_reasons: dict[str, int] = {}
    by_notes: dict[str, dict[str, int]] = {}
    documentation_qc: dict[str, dict[str, int]] = {}
    kept_words: list[list[tuple[str, int, int]]] = []
    notes_tables = []
    started = time.time()
    for block in range(max_blocks(needed, block_size)):
        if kept_total >= needed:
            break
        world = sample_records(
            generator, CONTEXTS[context_key], block_size,
            registry.rng(entropy, arm, generator, corpus_index, "world", block),
            documentation_rng=registry.rng(entropy, arm, generator, corpus_index, "documentation", block),
        )
        plans = []
        for i in range(block_size):
            pid = patient_id(entropy, arm, generator, corpus, block, i)
            prng = registry.rng(entropy, arm, generator, corpus_index, "scaffold", block * BLOCK_STRIDE + i)
            plans.append(build_plan(world, i, pid, prng))
        # Top-up blocks render only as many patients as still needed (with a margin).
        count = block_size if block == 0 else min(block_size, int(1.3 * (needed - kept_total)) + 10)
        seeds = [_render_seed(entropy, arm, generator, corpus_index, block * BLOCK_STRIDE + i) for i in range(count)]
        report = None
        if progress is not None:
            def report(done: int, total: int, block=block) -> None:
                if done % 50 == 0 or done == total:
                    progress(f"{arm}/{generator}/{corpus} block {block}: rendered {done}/{total}")
        results: list[RenderedPatient] = render_corpus(plans[:count], client, context_key, seeds, settings, report)
        keep_index = []
        for i, result in enumerate(results):
            rendered_total += 1
            for key in stats:
                if key not in ("notes", "planned_notes"):
                    stats[key] += getattr(result, key)
            stats["planned_notes"] += len(plans[i].notes)
            bucket = by_notes.setdefault(note_count_bucket(len(plans[i].notes)), {"rendered": 0, "kept": 0})
            bucket["rendered"] += 1
            bucket["kept"] += int(result.kept)
            source = world.patients[i].documentation
            assert source is not None
            for dimension in ("history", "feed", "style"):
                key = f"{dimension}/{getattr(source, dimension)}"
                counts = documentation_qc.setdefault(key, {"rendered": 0, "kept": 0})
                counts["rendered"] += 1
                counts["kept"] += int(result.kept)
            if result.kept:
                if sorted(note.day for note in plans[i].notes) != delivered_note_days(world, i):
                    raise ExportError(f"{plans[i].patient_id}: planned note days differ from the days the "
                                      "note-cadence features count")
                keep_index.append(i)
                kept_words.append(result.words)
                stats["notes"] += len(result.texts)
                cols = modality_columns(world, i) if generator == "longitudinal" else None
                rows.append(patient_row(plans[i], result.texts, cols))
            else:
                for fid in result.failure.get("failed", []):
                    key = fid.split(":")[0] + ":" + fid.split(":")[1]
                    failures[key] = failures.get(key, 0) + 1
                for reason in ("forbidden", "structure", "pre_diagnosis"):
                    if result.failure.get(reason):
                        failures[reason] = failures.get(reason, 0) + 1
                if result.failure.get("unlisted"):
                    failures["unlisted_value"] = failures.get("unlisted_value", 0) + 1
                for reason in ("contradicted", "value_free", "undocumented"):
                    for item in result.failure.get(reason, []):
                        failures[f"{reason}:{item}"] = failures.get(f"{reason}:{item}", 0) + 1
            for reason, count in result.repair_reasons.items():
                repair_reasons[reason] = repair_reasons.get(reason, 0) + count
        kept_total += len(keep_index)
        table = world.table.iloc[keep_index].copy()
        table.insert(0, "patient_id", [plans[i].patient_id for i in keep_index])
        tables.append(table)
        if generator == "longitudinal":
            notes = notes_only_table(world.table.iloc[keep_index].reset_index(drop=True),
                                     [world.patients[i] for i in keep_index])
            notes.insert(0, "patient_id", [plans[i].patient_id for i in keep_index])
            notes_tables.append(notes)
    if kept_total < needed:
        raise ExportError(f"{arm}/{generator}/{corpus}: only {kept_total} of {needed} patients passed QC")
    summary = {
        "documentation_version": DOCUMENTATION_VERSION,
        "patients_rendered": rendered_total,
        "patients_kept": kept_total,
        "patients_dropped": rendered_total - kept_total,
        "drop_rule_met": (rendered_total - kept_total) <= MAX_DROP_FRACTION * rendered_total,
        **stats,
        "words": word_summary(kept_words),
    }
    detail = {"by_documentation": documentation_qc,
              "failures_by_fact": failures, "repairs_by_reason": repair_reasons,
              "by_planned_notes": dict(sorted(by_notes.items(), key=lambda kv: int(kv[0].split("-")[0].rstrip("+")))),
              "wall_seconds": time.time() - started}
    return CorpusInputs(pd.concat(tables, ignore_index=True), rows, summary, detail,
                        pd.concat(notes_tables, ignore_index=True) if notes_tables else None)


def context_cohorts(pool: list[str], sizes: tuple[int, ...], treatment: dict[str, int],
                    rng: np.random.Generator) -> list[dict[str, Any]]:
    """One cohort per size (ascending) from a fresh permutation of the pool: disjoint consecutive blocks
    while they fit, else the permutation's first ``n`` patients (the whole pool when ``n`` is its size).
    Redrawn until every cohort has both treatment arms."""

    sizes = tuple(sorted(int(n) for n in sizes))
    if not sizes or sizes[0] < 1 or sizes[-1] > len(pool):
        raise ExportError(f"context sizes {sizes} do not fit a pool of {len(pool)}")
    for _ in range(200):
        order = [pool[i] for i in rng.permutation(len(pool))]
        cohorts, start = [], 0
        for size in sizes:
            if start + size <= len(pool):
                ids = order[start:start + size]
                start += size
            else:
                ids = order[:size]
            cohorts.append({"n_ctx": len(ids), "context_ids": ids})
        if all(len({treatment[p] for p in c["context_ids"]}) == 2 for c in cohorts):
            return cohorts
    raise ExportError("could not draw contexts with both treatment arms")


def generate_corpus(
    arm: str,
    generator: str,
    corpus_index: int,
    context_key: str,
    corpus: str,
    *,
    entropy: int,
    client: ChatClient,
    writer: dict[str, Any],
    paths: ArmPaths,
    settings: RenderSettings = RenderSettings(),
    n_simulated: int = 200_000,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if generator not in registry.RENDERED_GENERATORS:
        raise ExportError(f"{generator} corpora are derived from the longitudinal corpus "
                          "(derive_partial_modality_corpora), not rendered")
    cfg = registry.ARMS[arm]
    done_path = paths.corpus_input(generator, corpus) / "corpus.json"
    if done_path.is_file():
        summary = _read_completed(done_path)
        # A completed corpus bypasses the request cache. Check the same
        # writer and sampling contract before reusing all of its patients.
        if summary.get("writer") != writer:
            raise ExportError(f"{done_path} uses a different writer or request options. Use a separate input root.")
        saved = summary.get("render_settings", {})
        requested = json.loads(json.dumps(asdict(settings)))  # tuples are lists on disk
        changed = sorted(k for k, v in requested.items() if k != "workers" and saved.get(k) != v)
        if changed:
            raise ExportError(f"{done_path} uses different render settings ({', '.join(changed)}). "
                              "Use a separate input root.")
        return summary
    needed = cfg.needed(corpus)
    inputs = render_kept_patients(arm, generator, corpus_index, context_key, corpus, entropy=entropy,
                                  client=client, settings=settings, needed=needed,
                                  block_size=cfg.block_size, progress=progress)

    split_rng = registry.rng(entropy, arm, generator, corpus_index, "split")
    chosen = np.sort(split_rng.choice(len(inputs.table), size=needed, replace=False))
    order = split_rng.permutation(needed)
    table = inputs.table.iloc[chosen].reset_index(drop=True)
    rows = [inputs.rows[i] for i in chosen]
    query_idx, pool_idx = order[:cfg.query_size], order[cfg.query_size:]
    ids = table["patient_id"].tolist()
    query_ids = sorted(ids[i] for i in query_idx)
    pool_ids = sorted(ids[i] for i in pool_idx)
    context = CONTEXTS[context_key]

    out_in = paths.corpus_input(generator, corpus)
    out_or = paths.corpus_oracle(generator, corpus)
    schedule = registry.draw_schedule(arm, generator)
    mech_rng = registry.rng(entropy, arm, generator, corpus_index, "mechanism", 10_000)
    schedule = [schedule[i] for i in mech_rng.permutation(len(schedule))]
    regimes = corpus_regimes(len(schedule), mech_rng)

    draws_meta = []
    for k, ((mechanism, cell), regime) in enumerate(zip(schedule, regimes)):
        draws_meta.append(_write_draw(arm, generator, corpus_index, corpus, k, mechanism, cell, regime,
                                      table=table, context=context, ids=ids, pool_ids=pool_ids,
                                      entropy=entropy, paths=paths, n_simulated=n_simulated))

    frame = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    check_input_frame(list(frame.columns))
    patients = pa.Table.from_pylist(frame.to_dict("records"), schema=PATIENT_SCHEMA)
    _atomic_write(out_in / "patients.parquet", _parquet_bytes(patients))
    _atomic_write(out_in / "context.json", _json_bytes(context.question()))
    _atomic_write(out_in / "episodes.json", _json_bytes({"generator": generator, "corpus": corpus,
                                                         "query_ids": query_ids, "draws": draws_meta}))
    world = table.assign(is_query=table["patient_id"].isin(set(query_ids)))
    _atomic_write(out_or / "world.parquet", _parquet_bytes(pa.Table.from_pandas(world, preserve_index=False)))
    if inputs.notes_table is not None:
        notes = inputs.notes_table.iloc[chosen].reset_index(drop=True)
        if notes["patient_id"].tolist() != ids:
            raise ExportError(f"{generator}/{corpus}: the notes_only table's rows differ from the corpus's")
        notes = notes.assign(is_query=notes["patient_id"].isin(set(query_ids)))
        _atomic_write(out_or / NOTES_ONLY_WORLD, _parquet_bytes(pa.Table.from_pandas(notes, preserve_index=False)))
    _atomic_write(paths.corpus_cache(generator, corpus) / "qc_detail.json",
                  _json_bytes({**inputs.qc_detail, **inputs.summary}))
    summary = {"arm": arm, "generator": generator, "corpus": corpus, "context": context_key,
               "draws": len(draws_meta), "query": len(query_ids), "pool": len(pool_ids),
               "cohort_sizes": list(cfg.cohort_sizes(corpus)), "writer": writer,
               "render_settings": asdict(settings), "spec_sha256": spec_sha256(),
               "code_sha256": code_tree_sha256(), **inputs.summary}
    _atomic_write(done_path, _json_bytes(summary))
    return add_supplement_draws(arm, generator, corpus_index, context_key, corpus, entropy=entropy,
                                paths=paths, n_simulated=n_simulated)


def _write_draw(arm: str, generator: str, corpus_index: int, corpus: str, k: int, mechanism: str,
                cell: str, regime: str, *, table: pd.DataFrame, context: Any, ids: list[str],
                pool_ids: list[str], entropy: int, paths: ArmPaths, n_simulated: int) -> dict[str, Any]:
    """Fit, sample, and write draw ``d{k:02d}`` of a corpus; returns its ``episodes.json`` entry."""

    cfg = registry.ARMS[arm]
    out_in, out_or = paths.corpus_input(generator, corpus), paths.corpus_oracle(generator, corpus)
    dgp = f"d{k:02d}"
    draw = build_draw(table, context, dgp=dgp, mechanism=mechanism, cell=cell, regime=regime,
                      generator=generator, rng=registry.rng(entropy, arm, generator, corpus_index, "mechanism", k))
    oracle = draw.sample(table, registry.rng(entropy, arm, generator, corpus_index, "labels", k))
    oracle.insert(0, "patient_id", ids)
    oracle["true_ite_identified"] = identified_ite(
        draw, table, registry.rng(entropy, arm, generator, corpus_index, "projection", k),
        generator=generator, n_simulated=n_simulated)
    treatment = dict(zip(ids, oracle["treatment"].astype(int)))
    cohorts = context_cohorts(pool_ids, cfg.cohort_sizes(corpus), treatment,
                              registry.rng(entropy, arm, generator, corpus_index, "context_draw", k))
    labels = oracle.set_index("patient_id").loc[pool_ids, ["treatment", "outcome"]].reset_index()
    labels = labels.astype({"treatment": np.int8, "outcome": np.int8})
    assert tuple(labels.columns) == LABEL_COLUMNS
    _atomic_write(out_in / "labels" / f"{dgp}.parquet", _parquet_bytes(pa.Table.from_pandas(labels, preserve_index=False)))
    _atomic_write(out_or / f"{dgp}.parquet", _parquet_bytes(pa.Table.from_pandas(oracle, preserve_index=False)))
    _atomic_write(out_or / f"{dgp}.json", _json_bytes({**draw.to_json(), "corpus": corpus, "arm": arm,
                                                       "generator": generator}))
    return {"dgp": dgp, "cohorts": cohorts}


def derive_partial_modality_corpora(
    arm: str,
    corpus_index: int,
    context_key: str,
    corpus: str,
    *,
    entropy: int,
    paths: ArmPaths,
    n_simulated: int = 200_000,
    derived_generators: tuple[str, ...] = registry.DERIVED_GENERATORS,
) -> list[dict[str, Any]]:
    """Derive zero-extra-LLM-cost corpora (``notes_only``, ``longitudinal_no_pros``, ``pros_only``) from a
    finished ``longitudinal`` corpus.

    ``notes_only`` keeps the same patients' notes and drops every structured
    modality; its covariate table is the ``notes_only`` table the longitudinal
    corpus wrote (what the notes state), and it gets its own draws and
    supplement draws.
    """
    parent_in = paths.corpus_input("longitudinal", corpus)
    parent_or = paths.corpus_oracle("longitudinal", corpus)
    parent_done = parent_in / "corpus.json"
    if not parent_done.is_file():
        raise ExportError(f"longitudinal/{corpus} must be generated before deriving partial-modality corpora")

    parent_summary = _read_completed(parent_done)
    parent_episodes = json.loads((parent_in / "episodes.json").read_text(encoding="utf-8"))
    world_df = pd.read_parquet(parent_or / "world.parquet")
    query_ids = list(parent_episodes["query_ids"])
    query_set = set(query_ids)
    table = world_df.drop(columns=["is_query"]).reset_index(drop=True)
    ids = table["patient_id"].tolist()
    pool_ids = sorted(i for i in ids if i not in query_set)
    context = CONTEXTS[context_key]
    parent_rows = pq.read_table(parent_in / "patients.parquet").to_pylist()

    summaries: list[dict[str, Any]] = []
    for der_gen in derived_generators:
        if der_gen not in registry.DERIVED_GENERATORS:
            raise ExportError(f"unknown derived generator {der_gen!r}")
        done_path = paths.corpus_input(der_gen, corpus) / "corpus.json"
        if done_path.is_file():
            summaries.append(_read_completed(done_path))
            continue

        out_in = paths.corpus_input(der_gen, corpus)
        out_or = paths.corpus_oracle(der_gen, corpus)
        der_world, der_table = world_df, table
        if der_gen == "notes_only":
            der_world = pd.read_parquet(parent_or / NOTES_ONLY_WORLD)
            der_query = set(der_world.loc[der_world["is_query"], "patient_id"])
            if der_world["patient_id"].tolist() != ids or der_query != query_set:
                raise ExportError(f"longitudinal/{corpus}: {NOTES_ONLY_WORLD} does not match world.parquet")
            der_table = der_world.drop(columns=["is_query"]).reset_index(drop=True)
            der_rows = [{**r, "labs": [], "encounters": [], "vitals": [], "pros": []} for r in parent_rows]
        elif der_gen == "longitudinal_no_pros":
            der_rows = [{**r, "pros": []} for r in parent_rows]
        elif der_gen == "pros_only":
            der_rows = [
                {
                    "patient_id": r["patient_id"],
                    "clinical_text": "",
                    "notes": [],
                    "labs": [],
                    "encounters": [],
                    "vitals": [],
                    "pros": r["pros"],
                }
                for r in parent_rows
            ]
        else:
            raise ExportError(f"unsupported derived generator {der_gen!r}")

        schedule = registry.draw_schedule(arm, der_gen)
        mech_rng = registry.rng(entropy, arm, der_gen, corpus_index, "mechanism", 10_000)
        schedule = [schedule[i] for i in mech_rng.permutation(len(schedule))]
        regimes = corpus_regimes(len(schedule), mech_rng)
        draws_meta = [
            _write_draw(
                arm, der_gen, corpus_index, corpus, k, mechanism, cell, regime,
                table=der_table, context=context, ids=ids, pool_ids=pool_ids,
                entropy=entropy, paths=paths, n_simulated=n_simulated,
            )
            for k, ((mechanism, cell), regime) in enumerate(zip(schedule, regimes))
        ]

        check_input_frame(list(der_rows[0].keys()) if der_rows else list(INPUT_COLUMNS))
        patients = pa.Table.from_pylist(der_rows, schema=PATIENT_SCHEMA)
        _atomic_write(out_in / "patients.parquet", _parquet_bytes(patients))
        _atomic_write(out_in / "context.json", _json_bytes(context.question()))
        _atomic_write(
            out_in / "episodes.json",
            _json_bytes({"generator": der_gen, "corpus": corpus, "query_ids": query_ids, "draws": draws_meta}),
        )
        _atomic_write(out_or / "world.parquet", _parquet_bytes(pa.Table.from_pandas(der_world, preserve_index=False)))
        summary = {
            "arm": arm,
            "generator": der_gen,
            "corpus": corpus,
            "context": context_key,
            "derived_from": f"longitudinal/{corpus}",
            "draws": len(draws_meta),
            "query": len(query_ids),
            "pool": len(pool_ids),
            "cohort_sizes": list(registry.ARMS[arm].cohort_sizes(corpus)),
            "documentation_version": parent_summary["documentation_version"],
            "writer": parent_summary["writer"],
            "render_settings": parent_summary.get("render_settings", {}),
            "spec_sha256": spec_sha256(),
            "code_sha256": code_tree_sha256(),
            "patients_rendered": parent_summary["patients_rendered"],
            "patients_kept": parent_summary["patients_kept"],
            "patients_dropped": parent_summary["patients_dropped"],
            "drop_rule_met": parent_summary["drop_rule_met"],
            "requests": 0,
            "repairs": 0,
            "cached": 0,
            "truncated": 0,
            "reasoning_dropped": 0,
            "reasoning_rejected": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "checked_facts": 0,
            "first_attempt_failed": 0,
            "notes": 0 if der_gen == "pros_only" else parent_summary.get("notes", 0),
            **({} if der_gen == "pros_only" else {"words": parent_summary.get("words", {})}),
        }
        _atomic_write(done_path, _json_bytes(summary))
        summaries.append(add_supplement_draws(arm, der_gen, corpus_index, context_key, corpus, entropy=entropy,
                                              paths=paths, n_simulated=n_simulated))
    return summaries


def add_supplement_draws(
    arm: str,
    generator: str,
    corpus_index: int,
    context_key: str,
    corpus: str,
    *,
    entropy: int,
    paths: ArmPaths,
    n_simulated: int = 200_000,
) -> dict[str, Any]:
    """Append the arm's supplement draws that a finished corpus lacks; returns its summary.

    Supplement draws (``registry.supplement_schedule``) take the draw indices
    after the shuffled schedule and are fitted to the corpus's saved patient
    table, so nothing is rendered and the scheduled draws are untouched.
    """

    done_path = paths.corpus_input(generator, corpus) / "corpus.json"
    if not done_path.is_file():
        raise ExportError(f"{generator}/{corpus} has not been generated")
    summary = json.loads(done_path.read_text(encoding="utf-8"))
    supplement = registry.supplement_schedule(arm, generator)
    if not supplement:
        return summary
    out_in, out_or = paths.corpus_input(generator, corpus), paths.corpus_oracle(generator, corpus)
    episodes = json.loads((out_in / "episodes.json").read_text(encoding="utf-8"))
    first = len(registry.draw_schedule(arm, generator))
    present = {entry["dgp"] for entry in episodes["draws"]}
    missing = [(first + j, mechanism, cell) for j, (mechanism, cell) in enumerate(supplement)
               if f"d{first + j:02d}" not in present]
    if not missing:
        return summary
    world = pd.read_parquet(out_or / "world.parquet")
    query_ids = set(episodes["query_ids"])
    if set(world.loc[world["is_query"], "patient_id"]) != query_ids:
        raise ExportError(f"{generator}/{corpus}: world.parquet and episodes.json disagree on the query rows")
    table = world.drop(columns=["is_query"]).reset_index(drop=True)
    ids = table["patient_id"].tolist()
    pool_ids = sorted(i for i in ids if i not in query_ids)
    context = CONTEXTS[context_key]
    for k, mechanism, cell in missing:
        episodes["draws"].append(_write_draw(
            arm, generator, corpus_index, corpus, k, mechanism, cell,
            registry.supplement_regime(corpus_index, k - first), table=table, context=context, ids=ids,
            pool_ids=pool_ids, entropy=entropy, paths=paths, n_simulated=n_simulated))
    _atomic_write(out_in / "episodes.json", _json_bytes(episodes))
    summary = {**summary, "draws": len(episodes["draws"]),
               "supplement_draws": [f"d{first + j:02d}" for j in range(len(supplement))]}
    _atomic_write(done_path, _json_bytes(summary))
    return summary


# --------------------------------------------------------------------------
# Manifest and verification
# --------------------------------------------------------------------------


def _input_files(arm_dir: Path) -> list[Path]:
    out = []
    for path in sorted(arm_dir.rglob("*")):
        if not path.is_file() or path.name in {"manifest.json", SEALED_MARKER} or path.name.startswith(".tmp-"):
            continue
        if "oracle" in path.relative_to(arm_dir).parts:
            continue
        out.append(path)
    return out


def drop_rule(qc: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The contract's drop rule over an arm's corpora: at most ``MAX_DROP_FRACTION`` of rendered patients dropped.

    Rendering never stops on the rule (it tops up until each corpus has its patients); ``finalize`` and
    ``verify`` refuse an arm where any corpus breaks it.
    """

    corpora = {}
    for key, entry in qc.items():
        rendered, dropped = int(entry["patients_rendered"]), int(entry["patients_dropped"])
        met = bool(entry["drop_rule_met"]) and dropped <= MAX_DROP_FRACTION * rendered
        corpora[key] = {"drop_fraction": dropped / rendered if rendered else 0.0, "met": met}
    return {"max_drop_fraction": MAX_DROP_FRACTION, "met": all(c["met"] for c in corpora.values()),
            "corpora": corpora}


def finalize_arm(paths: ArmPaths) -> dict[str, Any]:
    arm_dir = paths.input_dir
    corpora, qc = [], {}
    for done in sorted(arm_dir.glob("*/*/corpus.json")):
        summary = _read_completed(done)
        corpora.append({"generator": summary["generator"], "corpus": summary["corpus"],
                        "pool": summary.get("pool"), "query": summary.get("query"),
                        "cohort_sizes": summary.get("cohort_sizes")})
        qc[f"{summary['generator']}/{summary['corpus']}"] = {
            k: summary[k] for k in ("patients_rendered", "patients_kept", "patients_dropped", "drop_rule_met")}
    if not corpora:
        raise ExportError(f"no finished corpora under {arm_dir}")
    rule = drop_rule(qc)
    if not rule["met"]:
        (arm_dir / "manifest.json").unlink(missing_ok=True)
        broken = {k: round(v["drop_fraction"], 4) for k, v in rule["corpora"].items() if not v["met"]}
        raise ExportError(f"{paths.arm}: QC dropped more than {MAX_DROP_FRACTION:.0%} of rendered patients "
                          f"(drop fraction by corpus: {broken}); no manifest written")
    files = {}
    for path in _input_files(arm_dir):
        data = path.read_bytes()
        files[str(path.relative_to(arm_dir))] = {"sha256": sha256_bytes(data), "bytes": len(data)}
    writers = sorted({json.dumps(json.loads(d.read_text())["writer"], sort_keys=True)
                      for d in arm_dir.glob("*/*/corpus.json")})
    manifest = {
        "schema_version": EXPORT_SCHEMA,
        "arm": paths.arm,
        "corpora": corpora,
        "files": files,
        "spec_sha256": spec_sha256(),
        "code_sha256": code_tree_sha256(),
        "freeze": json.loads(FREEZE_PATH.read_text()) if FREEZE_PATH.is_file() else None,
        "writers": [json.loads(w) for w in writers],
        "qc": qc,
        "drop_rule": rule,
    }
    if paths.sealed_root is not None:
        (arm_dir / SEALED_MARKER).write_text("sealed test-tier inputs\n", encoding="utf-8")
    _atomic_write(arm_dir / "manifest.json", _json_bytes(manifest))
    return manifest


def verify_arm(paths: ArmPaths) -> dict[str, Any]:
    """Re-hash every input file and re-check the input contract; returns counts only."""

    manifest = json.loads((paths.input_dir / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    if "drop_rule" not in manifest or not drop_rule(manifest.get("qc", {}))["met"] or \
            not manifest["drop_rule"].get("met"):
        problems.append(f"drop rule not met (more than {MAX_DROP_FRACTION:.0%} of rendered patients dropped "
                        "in some corpus, or no drop-rule record)")
    for relative, entry in manifest["files"].items():
        data = (paths.input_dir / relative).read_bytes()
        if sha256_bytes(data) != entry["sha256"]:
            problems.append(f"hash mismatch: {relative}")
            continue
        if relative.endswith("patients.parquet"):
            frame = pq.read_table(io.BytesIO(data)).to_pandas()
            try:
                check_input_frame(list(frame.columns))
            except ExportError as exc:
                problems.append(f"{relative}: {exc}")
    listed = set(manifest["files"])
    present = {str(p.relative_to(paths.input_dir)) for p in _input_files(paths.input_dir)}
    if present - listed:
        problems.append(f"unlisted files: {sorted(present - listed)}")
    cohorts = 0
    for entry in manifest["corpora"]:
        base = paths.corpus_input(entry["generator"], entry["corpus"])
        episodes = json.loads((base / "episodes.json").read_text(encoding="utf-8"))
        query = set(episodes["query_ids"])
        for draw in episodes["draws"]:
            labels = pq.read_table(base / "labels" / f"{draw['dgp']}.parquet").to_pandas()
            if set(labels["patient_id"]) & query:
                problems.append(f"{entry['corpus']}/{draw['dgp']}: query rows in labels")
            cohorts += len(draw["cohorts"])
    if problems:
        raise ExportError("; ".join(problems))
    return {"arm": paths.arm, "corpora": len(manifest["corpora"]), "files": len(manifest["files"]),
            "cohorts": cohorts}
