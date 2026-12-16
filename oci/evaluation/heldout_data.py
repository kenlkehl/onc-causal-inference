"""Read heldout_bench exports: model inputs before freezing, oracle truth after.

``heldout_bench`` (a separate top-level package that ``oci`` never imports)
writes each arm of the independent benchmark to files with this layout::

    INPUT_ROOT/{arm}/manifest.json
    INPUT_ROOT/{arm}/{generator}/{corpus}/patients.parquet    # inputs only
    INPUT_ROOT/{arm}/{generator}/{corpus}/context.json        # the clinical question
    INPUT_ROOT/{arm}/{generator}/{corpus}/episodes.json       # query rows and context draws
    INPUT_ROOT/{arm}/{generator}/{corpus}/labels/{dgp}.parquet  # context T/Y only
    INPUT_ROOT/{arm}/{generator}/{corpus}/corpus.json         # corpus summary (``derived_from``)

    ORACLE_ROOT/{arm}/{generator}/{corpus}/oracle/{dgp}.parquet  # true ITE, risks, propensity
    ORACLE_ROOT/{arm}/{generator}/{corpus}/oracle/{dgp}.json     # mechanism metadata
    ORACLE_ROOT/{arm}/{generator}/{corpus}/oracle/world.parquet  # true patient characteristics

For the validation arm the oracle sits beside the inputs (``ORACLE_ROOT`` is
``INPUT_ROOT``). For the sealed test arms it lives under
``$OCI_HELDOUT_ORACLE_ROOT``, outside the repository.

The bootstrap cluster of a cohort is its patient world
(:attr:`CohortSpec.cluster_key`): the corpus itself, or for a corpus derived
from another one (``notes_only``, ``longitudinal_no_pros``, and ``pros_only``
reuse the ``longitudinal`` corpus's patients and query rows; ``corpus.json``
names it in ``derived_from``) the parent corpus, so that the four generators
over one set of patients resample together.

:class:`HeldoutInputReader` reads only allow-listed input columns, checks every
file against the arm manifest, refuses oracle-like columns and query-row
labels, and records the hash of every file it parses. It scores the arms'
designed (standard) draws by default; program-mechanism draws that
``heldout_bench add-draws`` adds for the prior rounds
(:data:`PROGRAM_DRAW_PATTERN`, ``{prefix}{spec[:12]}_dNN``) are read only when
their name prefix is requested (``include_prefixes``), so a round run scores
only its own draws and the single-run evaluation never sees them. :func:`load_truths`
reads oracle files only after the predictions are frozen (it requires the
frozen run's verified digest) and only after the input reader is closed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from oci.evaluation.cate_metrics import CohortTruth
from oci.evaluation.tiers import assert_not_test_tier

EXPORT_SCHEMA = "heldout_bench_export_v1"
EXPORT_SCHEMA_V2 = "heldout_bench_export_v2"
EXPORT_SCHEMAS = (EXPORT_SCHEMA, EXPORT_SCHEMA_V2)
#: Columns of ``patients.parquet`` a method may see.
INPUT_COLUMNS = ("patient_id", "clinical_text", "notes", "labs", "encounters", "vitals", "pros")
#: Column-name prefixes that never appear in input files.
FORBIDDEN_PREFIXES = ("true_", "oracle_", "doc_", "ground_truth", "latent_")
LABEL_COLUMNS = ("patient_id", "treatment", "outcome")
SURVIVAL_LABEL_COLUMNS = ("patient_id", "treatment", "outcome", "event")
TABULAR_SIDECAR_FILE = "tabular.parquet"
ORACLE_REQUIRED = ("patient_id", "true_ite")
ORACLE_OPTIONAL = ("true_y0", "true_y1", "true_prop", "true_ite_identified", "true_in_overlap")
#: Arms scored by each ``--tier`` of the sealed evaluator.
TIER_ARMS: Mapping[str, tuple[str, ...]] = {
    "pilot": ("pilot",),
    "validation": ("validation",),
    "test": ("test_iid", "test_shift"),
}
#: Generators whose corpora are derived from another corpus's world (copied from
#: ``heldout_bench.registry.DERIVED_GENERATORS``; ``tests/test_heldout_bench.py``
#: checks the copy). Their ``corpus.json`` must name the parent in ``derived_from``.
DERIVED_GENERATORS = ("notes_only", "longitudinal_no_pros", "pros_only")
#: Generators whose worlds carry the documented SES items, so every corpus of
#: theirs needs ``oracle/world.parquet`` with ``ses_barrier_score`` (equity strata).
SES_GENERATORS = ("notes_only", "longitudinal", "longitudinal_no_pros", "pros_only")
#: Oracle table of true patient characteristics beside each corpus's draws.
WORLD_FILE = "world.parquet"
#: Names of program-mechanism draws added by ``heldout_bench add-draws``:
#: ``{prefix}{program_sha256[:12]}_d{k:02d}`` (prefix ``^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$``,
#: ``r01_`` for round 1, ``reserve_`` for the reserve). Their ``episodes.json`` entries
#: also carry ``"draw_source": "program"``.
PROGRAM_DRAW_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}[0-9a-f]{12}_d\d{2,}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class HeldoutDataError(ValueError):
    """An export file is missing, altered, or breaks the input/oracle separation."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_id(value: str, what: str) -> str:
    value = str(value)
    if not _SAFE_ID.match(value) or ".." in value:
        raise HeldoutDataError(f"unsafe {what} {value!r}")
    return value


def is_program_draw(dgp: str, draw_source: str | None = None) -> bool:
    """Whether a draw is a program-mechanism draw: ``draw_source == "program"`` in
    ``episodes.json``, or a name of the form :data:`PROGRAM_DRAW_PATTERN`."""

    return draw_source == "program" or bool(PROGRAM_DRAW_PATTERN.match(str(dgp)))


def _check_columns(columns: Iterable[str], where: str) -> None:
    reserved = {"treatment", "outcome", "event", "treatment_indicator", "outcome_indicator",
                "event_time", "event_indicator", "is_query"}
    bad = [c for c in columns if str(c).lower().startswith(FORBIDDEN_PREFIXES)
           or str(c).lower() in reserved]
    if bad:
        raise HeldoutDataError(f"{where} has oracle-like columns {bad}")


@dataclass(frozen=True)
class CohortSpec:
    """One scored cohort: a context draw of one DGP over one corpus."""

    arm: str
    generator: str
    corpus: str
    dgp: str
    n_ctx: int
    context_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    #: ``generator/corpus`` of the corpus whose world this one reuses (``derived_from``).
    derived_from: str | None = None
    outcome_type: str = "binary"
    hints_file: str | None = None
    horizon_days: float | None = None

    @property
    def corpus_key(self) -> str:
        """One exported corpus (its inputs and oracle files)."""

        return f"{self.arm}/{self.generator}/{self.corpus}"

    @property
    def cluster_key(self) -> str:
        """The bootstrap cluster: the patient world, shared by a corpus and those derived from it."""

        return f"{self.arm}/{self.derived_from}" if self.derived_from else self.corpus_key

    @property
    def dgp_key(self) -> str:
        return f"{self.corpus_key}/{self.dgp}"

    @property
    def cohort_id(self) -> str:
        return f"{self.dgp_key}/n{self.n_ctx}"

    def labels(self) -> dict[str, Any]:
        """Grouping fields attached to every scored record."""

        out = {"arm": self.arm, "generator": self.generator, "n_ctx": self.n_ctx}
        if self.horizon_days is not None:
            out["horizon_days"] = self.horizon_days
        return out

    def seed(self) -> int:
        """A stable per-cohort seed for stochastic methods."""

        return int.from_bytes(hashlib.sha256(self.cohort_id.encode()).digest()[:4], "big")


@dataclass(frozen=True)
class CohortInputs:
    """Everything a method may use for one cohort.

    ``patients`` holds the context rows (in ``spec.context_ids`` order)
    followed by the query rows (in ``spec.query_ids`` order), restricted to
    :data:`INPUT_COLUMNS`.
    """

    spec: CohortSpec
    patients: pd.DataFrame
    t_ctx: np.ndarray
    y_ctx: np.ndarray
    question: Mapping[str, Any] = field(default_factory=dict)
    outcome_type: str = "binary"
    event_ctx: np.ndarray | None = None
    tabular_cols: tuple[str, ...] = ()
    role_hint_spec: Any = None

    @property
    def n_ctx(self) -> int:
        return len(self.spec.context_ids)

    @property
    def context(self) -> pd.DataFrame:
        return self.patients.iloc[: self.n_ctx]

    @property
    def query(self) -> pd.DataFrame:
        return self.patients.iloc[self.n_ctx:]


class HeldoutInputReader:
    """Reads the input side of one or more exported arms, hashing what it parses."""

    def __init__(
        self,
        root: str | Path,
        arms: Sequence[str],
        *,
        allow_sealed: bool = False,
        include_prefixes: Sequence[str] = (),
        include_standard: bool = True,
        cache_one_corpus: bool = False,
    ) -> None:
        """``include_standard`` keeps the designed draws (every name that is not a
        program draw); ``include_prefixes`` adds the program draws whose names start
        with one of the prefixes (``("r01_",)`` for a round, ``("reserve_",)``)."""

        self.root = Path(root)
        self.arms = tuple(_check_id(a, "arm") for a in arms)
        self.allow_sealed = bool(allow_sealed)
        self.include_prefixes = tuple(str(p) for p in include_prefixes)
        self.include_standard = bool(include_standard)
        self.cache_one_corpus = bool(cache_one_corpus)
        self.hashes: dict[str, str] = {}
        self._frozen = False
        self._manifests: dict[str, dict[str, Any]] = {}
        self._manifest_sha: dict[str, str] = {}
        self._patients: dict[str, pd.DataFrame] = {}
        self._tabular: dict[str, tuple[pd.DataFrame | None, tuple[str, ...]]] = {}
        self._episodes: dict[str, dict[str, Any]] = {}
        self._derived: dict[str, str | None] = {}
        for arm in self.arms:
            path = self.root / arm / "manifest.json"
            data = self._read_raw(path)
            manifest = json.loads(data.decode("utf-8"))
            if manifest.get("schema_version") not in EXPORT_SCHEMAS:
                raise HeldoutDataError(f"{path}: schema {manifest.get('schema_version')!r}")
            if manifest.get("arm") != arm:
                raise HeldoutDataError(f"{path}: manifest is for arm {manifest.get('arm')!r}")
            self._manifests[arm] = manifest
            self._manifest_sha[arm] = _sha256(data)

    def worker_args(self) -> tuple[str, dict[str, Any]]:
        """``(factory, kwargs)`` that rebuild this reader in a worker process."""

        kwargs: dict[str, Any] = {"root": str(self.root), "arms": list(self.arms), "allow_sealed": self.allow_sealed}
        if self.cache_one_corpus:
            kwargs["cache_one_corpus"] = True
        if self.include_prefixes or not self.include_standard:
            kwargs.update(include_prefixes=list(self.include_prefixes), include_standard=self.include_standard)
        return ("oci.evaluation.heldout_data:HeldoutInputReader", kwargs)

    def keeps_draw(self, dgp: str, draw_source: str | None = None) -> bool:
        """Whether this reader scores a draw (see ``__init__``)."""

        if is_program_draw(dgp, draw_source):
            return any(str(dgp).startswith(prefix) for prefix in self.include_prefixes)
        return self.include_standard

    # -- file access -----------------------------------------------------

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> dict[str, str]:
        """Close the reader; oracle data may load only after this."""

        self._frozen = True
        if self.cache_one_corpus:
            self._patients.clear()
            self._tabular.clear()
        return dict(self.hashes)

    def _read_raw(self, path: Path) -> bytes:
        if self._frozen:
            raise RuntimeError("input reads are closed: oracle data may already be loaded")
        assert_not_test_tier(path, allow_sealed=self.allow_sealed)
        if not path.is_file():
            raise HeldoutDataError(f"missing export file {path}")
        data = path.read_bytes()
        self.hashes[str(path.relative_to(self.root))] = _sha256(data)
        return data

    def _read_checked(self, arm: str, relative: str) -> bytes:
        data = self._read_raw(self.root / arm / relative)
        entry = self._manifests[arm].get("files", {}).get(relative)
        if entry is None:
            raise HeldoutDataError(f"{arm}/{relative} is not listed in the arm manifest")
        if entry.get("sha256") != _sha256(data):
            raise HeldoutDataError(f"{arm}/{relative} does not match its manifest hash")
        return data

    def manifest_sha256(self) -> dict[str, str]:
        return dict(self._manifest_sha)

    def manifest(self, arm: str) -> Mapping[str, Any]:
        return self._manifests[arm]

    # -- corpora and cohorts ----------------------------------------------

    def corpora(self) -> list[tuple[str, str, str]]:
        out = []
        for arm in self.arms:
            for entry in self._manifests[arm].get("corpora", []):
                out.append(
                    (
                        arm,
                        _check_id(entry["generator"], "generator"),
                        _check_id(entry["corpus"], "corpus"),
                    )
                )
        return sorted(out)

    def corpus_sizes(self) -> dict[tuple[str, str, str], dict[str, Any]]:
        """Per ``(arm, generator, corpus)``: its context ``pool``, ``query`` rows, and ``cohort_sizes`` (the
        grid sizes below its pool and the whole pool) from the arm manifest; ``None`` where an older
        manifest does not record them. Corpora of one arm have different pools."""

        out: dict[tuple[str, str, str], dict[str, Any]] = {}
        for arm in self.arms:
            for entry in self._manifests[arm].get("corpora", []):
                key = (arm, _check_id(entry["generator"], "generator"), _check_id(entry["corpus"], "corpus"))
                sizes = entry.get("cohort_sizes")
                out[key] = {"pool": None if entry.get("pool") is None else int(entry["pool"]),
                            "query": None if entry.get("query") is None else int(entry["query"]),
                            "cohort_sizes": None if sizes is None else [int(n) for n in sizes]}
        return out

    def _episodes_for(self, arm: str, generator: str, corpus: str) -> dict[str, Any]:
        key = f"{arm}/{generator}/{corpus}"
        if key not in self._episodes:
            data = self._read_checked(arm, f"{generator}/{corpus}/episodes.json")
            episodes = json.loads(data.decode("utf-8"))
            if episodes.get("generator") != generator or episodes.get("corpus") != corpus:
                raise HeldoutDataError(f"{key}/episodes.json names another corpus")
            self._episodes[key] = episodes
        return self._episodes[key]

    def derived_from(self, arm: str, generator: str, corpus: str) -> str | None:
        """``generator/corpus`` of the parent whose world a derived corpus reuses, else ``None``.

        Read from the corpus's ``corpus.json`` (checked against the manifest).
        A corpus of a :data:`DERIVED_GENERATORS` generator must name a parent
        corpus of the same arm that is not itself derived and has the same
        query rows.
        """

        key = f"{arm}/{generator}/{corpus}"
        if key in self._derived:
            return self._derived[key]
        relative = f"{generator}/{corpus}/corpus.json"
        parent = None
        if relative in self._manifests[arm].get("files", {}):
            summary = json.loads(self._read_checked(arm, relative).decode("utf-8"))
            parent = summary.get("derived_from") or None
        if parent is None:
            if generator in DERIVED_GENERATORS:
                raise HeldoutDataError(f"{key} is a derived corpus but its corpus.json has no derived_from")
            self._derived[key] = None
            return None
        parts = str(parent).split("/")
        if len(parts) != 2:
            raise HeldoutDataError(f"{key}: derived_from {parent!r} is not 'generator/corpus'")
        p_gen, p_corpus = (_check_id(parts[0], "generator"), _check_id(parts[1], "corpus"))
        if (arm, p_gen, p_corpus) not in set(self.corpora()) or (p_gen, p_corpus) == (generator, corpus):
            raise HeldoutDataError(f"{key}: derived_from {parent!r} is not another corpus of the arm")
        if self.derived_from(arm, p_gen, p_corpus) is not None:
            raise HeldoutDataError(f"{key}: its parent {parent!r} is itself derived")
        mine = self._episodes_for(arm, generator, corpus)["query_ids"]
        theirs = self._episodes_for(arm, p_gen, p_corpus)["query_ids"]
        if sorted(map(str, mine)) != sorted(map(str, theirs)):
            raise HeldoutDataError(f"{key}: query rows differ from its parent {parent!r}")
        self._derived[key] = f"{p_gen}/{p_corpus}"
        return self._derived[key]

    def cohorts(self) -> list[CohortSpec]:
        specs: list[CohortSpec] = []
        sizes = self.corpus_sizes()
        for arm, generator, corpus in self.corpora():
            episodes = self._episodes_for(arm, generator, corpus)
            parent = self.derived_from(arm, generator, corpus)
            query = tuple(str(p) for p in episodes["query_ids"])
            if len(set(query)) != len(query):
                raise HeldoutDataError(f"{arm}/{generator}/{corpus}: duplicate query rows")
            declared = sizes[(arm, generator, corpus)]
            allowed = set(declared["cohort_sizes"]) if declared["cohort_sizes"] is not None else None
            if declared["query"] is not None and declared["query"] != len(query):
                raise HeldoutDataError(f"{arm}/{generator}/{corpus}: {len(query)} query rows, the manifest "
                                       f"{declared['query']}")
            for draw in episodes["draws"]:
                dgp = _check_id(draw["dgp"], "dgp")
                if not self.keeps_draw(dgp, draw.get("draw_source")):
                    continue
                draw_otype = str(draw.get("outcome_type", "binary"))
                if draw_otype not in ("binary", "continuous", "survival", "rmst"):
                    raise HeldoutDataError(f"{arm}/{generator}/{corpus}/{dgp}: unsupported outcome_type {draw_otype!r}")
                horizon = None
                if draw_otype == "rmst":
                    from causal_programs.rmst import horizon_days

                    horizon = horizon_days(draw.get("horizon_days"))
                raw_hints = draw.get("hints_file")
                hints_file = str(raw_hints) if raw_hints else None
                if hints_file is not None and hints_file != f"hints/{dgp}.json":
                    raise HeldoutDataError(f"{arm}/{generator}/{corpus}/{dgp}: unsafe hints_file {hints_file!r}")
                for cohort in draw["cohorts"]:
                    context = tuple(str(p) for p in cohort["context_ids"])
                    if set(context) & set(query):
                        raise HeldoutDataError(
                            f"{arm}/{generator}/{corpus}/{dgp}: context and query rows overlap"
                        )
                    if len(set(context)) != len(context):
                        raise HeldoutDataError(f"{arm}/{generator}/{corpus}/{dgp}: duplicate context rows")
                    if allowed is not None and int(cohort["n_ctx"]) not in allowed:
                        raise HeldoutDataError(f"{arm}/{generator}/{corpus}/{dgp}: context size {cohort['n_ctx']} "
                                               "is not one of the corpus's cohort sizes")
                    specs.append(
                        CohortSpec(
                            arm=arm,
                            generator=generator,
                            corpus=corpus,
                            dgp=dgp,
                            n_ctx=int(cohort["n_ctx"]),
                            context_ids=context,
                            query_ids=query,
                            derived_from=parent,
                            outcome_type=draw_otype, horizon_days=horizon,
                            hints_file=hints_file,
                        )
                    )
                    if len(context) != specs[-1].n_ctx:
                        raise HeldoutDataError(f"{specs[-1].cohort_id}: n_ctx disagrees with its rows")
        ids = [s.cohort_id for s in specs]
        if len(set(ids)) != len(ids):
            raise HeldoutDataError("duplicate cohort identifiers in the export")
        return specs

    def patients(self, arm: str, generator: str, corpus: str) -> pd.DataFrame:
        key = f"{arm}/{generator}/{corpus}"
        if key not in self._patients:
            if self.cache_one_corpus:
                self._patients.clear()
            data = self._read_checked(arm, f"{generator}/{corpus}/patients.parquet")
            frame = pd.read_parquet(io.BytesIO(data))
            _check_columns(frame.columns, f"{key}/patients.parquet")
            unknown = [c for c in frame.columns if c not in INPUT_COLUMNS]
            if unknown:
                raise HeldoutDataError(f"{key}/patients.parquet has columns outside the allow-list: {unknown}")
            frame = frame.assign(patient_id=frame["patient_id"].astype(str))
            if frame["patient_id"].duplicated().any():
                raise HeldoutDataError(f"{key}/patients.parquet repeats patient IDs")
            self._patients[key] = frame.set_index("patient_id", drop=False)
        return self._patients[key]

    def question(self, arm: str, generator: str, corpus: str) -> dict[str, Any]:
        data = self._read_checked(arm, f"{generator}/{corpus}/context.json")
        return json.loads(data.decode("utf-8"))

    def tabular_sidecar(self, arm: str, generator: str, corpus: str) -> tuple[pd.DataFrame | None, tuple[str, ...]]:
        """Optional pre-structured baseline patient table (``tabular.parquet``), manifest-checked."""
        key = f"{arm}/{generator}/{corpus}"
        if key not in self._tabular:
            if self.cache_one_corpus:
                self._tabular.clear()
            rel = f"{generator}/{corpus}/{TABULAR_SIDECAR_FILE}"
            if rel not in self._manifests[arm].get("files", {}):
                self._tabular[key] = (None, ())
            else:
                data = self._read_checked(arm, rel)
                frame = pd.read_parquet(io.BytesIO(data))
                if "patient_id" not in frame.columns:
                    raise HeldoutDataError(f"{key}/{TABULAR_SIDECAR_FILE} lacks patient_id")
                _check_columns(frame.columns, f"{key}/{TABULAR_SIDECAR_FILE}")
                overlap = [c for c in frame.columns if c != "patient_id" and c in INPUT_COLUMNS]
                if overlap:
                    raise HeldoutDataError(f"{key}/{TABULAR_SIDECAR_FILE} overlaps patients.parquet columns {overlap}")
                frame = frame.assign(patient_id=frame["patient_id"].astype(str))
                if frame["patient_id"].duplicated().any():
                    raise HeldoutDataError(f"{key}/{TABULAR_SIDECAR_FILE} repeats patient IDs")
                cols = tuple(c for c in frame.columns if c != "patient_id")
                self._tabular[key] = (frame.set_index("patient_id"), cols)
        return self._tabular[key]

    def role_hints(self, spec: CohortSpec):
        """Optional blinded clinical role hints (``hints/{dgp}.json``), manifest-checked."""
        if not spec.hints_file:
            return None
        from oci.tabular_pfn.outcomes import parse_role_hints_json

        rel = f"{spec.generator}/{spec.corpus}/{spec.hints_file}"
        data = self._read_checked(spec.arm, rel)
        payload = json.loads(data.decode("utf-8"))
        try:
            hint_spec = parse_role_hints_json(payload)
        except ValueError as exc:
            raise HeldoutDataError(f"{spec.dgp_key}/{spec.hints_file}: {exc}") from exc
        _check_columns(hint_spec.all_cols, f"{spec.dgp_key}/{spec.hints_file}")
        return None if hint_spec.is_empty else hint_spec

    def labels(self, spec: CohortSpec) -> pd.DataFrame:
        data = self._read_checked(spec.arm, f"{spec.generator}/{spec.corpus}/labels/{spec.dgp}.parquet")
        frame = pd.read_parquet(io.BytesIO(data))
        expected = SURVIVAL_LABEL_COLUMNS if spec.outcome_type in ("survival", "rmst") else LABEL_COLUMNS
        if tuple(frame.columns) != expected:
            raise HeldoutDataError(f"{spec.dgp_key} labels have columns {list(frame.columns)}")
        frame = frame.assign(patient_id=frame["patient_id"].astype(str))
        if set(frame["patient_id"]) & set(spec.query_ids):
            raise HeldoutDataError(f"{spec.dgp_key} labels include query rows")
        t_vals = set(np.unique(frame["treatment"].to_numpy(dtype=np.float64)))
        if not t_vals <= {0.0, 1.0}:
            raise HeldoutDataError(f"{spec.dgp_key} treatment is not binary")
        y_arr = frame["outcome"].to_numpy(dtype=np.float64)
        if spec.outcome_type == "binary":
            if not set(np.unique(y_arr)) <= {0.0, 1.0}:
                raise HeldoutDataError(f"{spec.dgp_key} outcome is not binary")
        elif spec.outcome_type == "continuous":
            if not np.all(np.isfinite(y_arr)):
                raise HeldoutDataError(f"{spec.dgp_key} continuous outcome contains non-finite values")
        else:
            if not np.all(np.isfinite(y_arr)) or not np.all(y_arr > 0.0):
                raise HeldoutDataError(f"{spec.dgp_key} survival outcome times must be strictly positive and finite")
            if spec.outcome_type == "rmst" and (y_arr > spec.horizon_days).any():
                raise HeldoutDataError(f"{spec.dgp_key} RMST follow-up exceeds the horizon")
            ev_vals = set(np.unique(frame["event"].to_numpy(dtype=np.float64)))
            if not ev_vals <= {0.0, 1.0}:
                raise HeldoutDataError(f"{spec.dgp_key} event is not binary")
        return frame.set_index("patient_id")

    def inputs(self, spec: CohortSpec) -> CohortInputs:
        patients = self.patients(spec.arm, spec.generator, spec.corpus)
        tab_df, tab_cols = self.tabular_sidecar(spec.arm, spec.generator, spec.corpus)
        labels = self.labels(spec)
        missing = [p for p in spec.context_ids if p not in labels.index]
        if missing:
            raise HeldoutDataError(f"{spec.cohort_id}: {len(missing)} context rows have no labels")
        rows = list(spec.context_ids) + list(spec.query_ids)
        absent = [p for p in rows if p not in patients.index]
        if absent:
            raise HeldoutDataError(f"{spec.cohort_id}: {len(absent)} rows are not in patients.parquet")
        ctx_labels = labels.loc[list(spec.context_ids)]
        t = ctx_labels["treatment"].to_numpy(dtype=np.float64)
        y = ctx_labels["outcome"].to_numpy(dtype=np.float64)
        ev = (
            ctx_labels["event"].to_numpy(dtype=np.float64)
            if spec.outcome_type in ("survival", "rmst")
            else None
        )
        if t.min() == t.max():
            raise HeldoutDataError(f"{spec.cohort_id}: the context has a single treatment arm")
        pat_out = patients.loc[rows].reset_index(drop=True)
        if tab_df is not None and tab_cols:
            absent_tab = [p for p in rows if p not in tab_df.index]
            if absent_tab:
                raise HeldoutDataError(
                    f"{spec.cohort_id}: {len(absent_tab)} rows are not in {TABULAR_SIDECAR_FILE}"
                )
            tab_slice = tab_df.loc[rows, list(tab_cols)].reset_index(drop=True)
            pat_out = pd.concat([pat_out, tab_slice], axis=1)
        rh_spec = self.role_hints(spec)
        # A single chart collection can have draws with different estimands.
        # Preserve the treatment question and bind the outcome to this draw.
        question = dict(self.question(spec.arm, spec.generator, spec.corpus))
        by_draw = question.pop("outcomes_by_draw", {})
        if not isinstance(by_draw, dict):
            raise HeldoutDataError(f"{spec.dgp_key}: expected an outcome label mapping")
        if spec.dgp in by_draw:
            label = by_draw[spec.dgp]
            if not isinstance(label, str) or not label.strip():
                raise HeldoutDataError(f"{spec.dgp_key}: invalid outcome label")
            question["outcome"] = label
        elif spec.outcome_type == "rmst":
            question["outcome"] = f"restricted mean event-free time through day {spec.horizon_days:g} (days)"
        elif spec.outcome_type == "continuous":
            question["outcome"] = "simulated continuous response in study-specific units"
        elif spec.outcome_type == "survival":
            question["outcome"] = "time to the simulated event (conditional log hazard ratio)"
        return CohortInputs(
            spec=spec,
            patients=pat_out,
            t_ctx=t,
            y_ctx=y,
            question=question,
            outcome_type=spec.outcome_type,
            event_ctx=ev,
            tabular_cols=tab_cols,
            role_hint_spec=rh_spec,
        )


@dataclass(frozen=True)
class OracleBundle:
    """Truths per cohort, the identified-estimand truths, overlap masks, and DGP metadata.

    ``identified`` holds the cohorts whose identified ITE differs from the true
    ITE (the MNAR and latent cells). ``overlap`` maps a cohort to its query
    rows' ``true_in_overlap`` mask when some query row lies outside overlap
    (the structural-positivity cells). ``equity_strata`` maps each SES-barrier
    stratum to the query-row masks of the cohorts with rows in it.
    """

    truths: dict[str, CohortTruth]
    identified: dict[str, CohortTruth]
    metadata: dict[str, dict[str, Any]]
    hashes: dict[str, str]
    overlap: dict[str, np.ndarray] = field(default_factory=dict)
    equity_strata: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


def load_truths(
    oracle_root: str | Path,
    specs: Sequence[CohortSpec],
    *,
    frozen_digest: str,
    verified_digest: str,
    reader: HeldoutInputReader,
    allow_sealed: bool = False,
    ses_generators: Iterable[str] = SES_GENERATORS,
) -> OracleBundle:
    """Oracle truth for every cohort, after the predictions are frozen.

    ``frozen_digest`` is the digest recorded at freeze time and
    ``verified_digest`` the digest recomputed from the files on disk; they must
    match, and ``reader`` must already be closed. Every oracle file read,
    ``world.parquet`` included, is hashed into ``hashes``. A corpus of a
    generator in ``ses_generators`` must have a ``world.parquet`` with a finite
    ``ses_barrier_score`` for every query row (the equity strata are never
    silently dropped).
    """

    if not reader.frozen:
        raise RuntimeError("freeze the input reader before loading oracle data")
    if not frozen_digest or frozen_digest != verified_digest:
        raise RuntimeError("predictions are not frozen or no longer match their digest")
    root = Path(oracle_root)
    truths: dict[str, CohortTruth] = {}
    identified: dict[str, CohortTruth] = {}
    overlap: dict[str, np.ndarray] = {}
    equity_strata: dict[str, dict[str, np.ndarray]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    cache: dict[str, pd.DataFrame] = {}
    world_cache: dict[str, pd.DataFrame | None] = {}
    ses_generators = frozenset(ses_generators)
    for spec in specs:
        base = root / spec.arm / spec.generator / spec.corpus / "oracle"
        if spec.dgp_key not in cache:
            path = base / f"{spec.dgp}.parquet"
            assert_not_test_tier(path, allow_sealed=allow_sealed)
            data = path.read_bytes()
            hashes[str(path.relative_to(root))] = _sha256(data)
            frame = pd.read_parquet(io.BytesIO(data))
            missing = [c for c in ORACLE_REQUIRED if c not in frame.columns]
            if missing:
                raise HeldoutDataError(f"{path} lacks {missing}")
            frame = frame.assign(patient_id=frame["patient_id"].astype(str)).set_index("patient_id")
            cache[spec.dgp_key] = frame
            meta_path = base / f"{spec.dgp}.json"
            if meta_path.is_file():
                raw = meta_path.read_bytes()
                hashes[str(meta_path.relative_to(root))] = _sha256(raw)
                metadata[spec.dgp_key] = json.loads(raw.decode("utf-8"))
            else:
                metadata[spec.dgp_key] = {}
        if spec.corpus_key not in world_cache:
            wpath = base / WORLD_FILE
            needs_ses = spec.generator in ses_generators
            world_cache[spec.corpus_key] = None
            assert_not_test_tier(wpath, allow_sealed=allow_sealed)
            if wpath.is_file():
                wdata = wpath.read_bytes()
                hashes[str(wpath.relative_to(root))] = _sha256(wdata)
                wdf = pd.read_parquet(io.BytesIO(wdata))
                if "patient_id" in wdf.columns and "ses_barrier_score" in wdf.columns:
                    wdf = wdf.assign(patient_id=wdf["patient_id"].astype(str)).set_index("patient_id")
                    world_cache[spec.corpus_key] = wdf
                elif needs_ses:
                    raise HeldoutDataError(f"{wpath} lacks patient_id or ses_barrier_score")
            elif needs_ses:
                raise HeldoutDataError(f"{spec.corpus_key} has no oracle {WORLD_FILE} for its equity strata")

        frame = cache[spec.dgp_key]
        query = frame.loc[list(spec.query_ids)]
        context = frame.loc[list(spec.context_ids)]

        def column(name: str) -> np.ndarray | None:
            return query[name].to_numpy(dtype=np.float64) if name in query.columns else None

        meta_d = metadata[spec.dgp_key]
        otype = str(meta_d.get("outcome_type", spec.outcome_type))
        raw_scale = meta_d.get("outcome_scale")
        if otype != spec.outcome_type:
            raise HeldoutDataError("Endpoint mismatch between inputs and oracle")
        if "rmst" in (otype, spec.outcome_type) and (
            otype != spec.outcome_type or spec.horizon_days is None or raw_scale != spec.horizon_days
        ):
            raise HeldoutDataError(f"{spec.dgp_key}: RMST horizon differs from oracle")
        if raw_scale is None and isinstance(meta_d.get("achieved"), Mapping):
            raw_scale = meta_d["achieved"].get("outcome_scale")
        if raw_scale is None and otype == "continuous" and "outcome" in context.columns:
            ctx_sd = float(np.std(context["outcome"].to_numpy(dtype=np.float64)))
            raw_scale = ctx_sd if np.isfinite(ctx_sd) and ctx_sd > 1e-6 else 1.0
        oscale = None if raw_scale is None else float(raw_scale)

        truths[spec.cohort_id] = CohortTruth(
            cohort_id=spec.cohort_id,
            true_ite=query["true_ite"].to_numpy(dtype=np.float64),
            true_y0=column("true_y0"),
            true_y1=column("true_y1"),
            true_prop=column("true_prop"),
            ate_target=float(context["true_ite"].mean()),
            outcome_type=otype,
            outcome_scale=oscale,
        )
        if "true_ite_identified" in frame.columns and not np.array_equal(
            frame["true_ite_identified"].to_numpy(dtype=np.float64),
            frame["true_ite"].to_numpy(dtype=np.float64),
        ):
            identified[spec.cohort_id] = CohortTruth(
                cohort_id=spec.cohort_id,
                true_ite=query["true_ite_identified"].to_numpy(dtype=np.float64),
                true_y0=None,
                true_y1=None,
                true_prop=column("true_prop"),
                ate_target=float(context["true_ite_identified"].mean()),
                outcome_type=otype,
                outcome_scale=oscale,
            )
        if "true_in_overlap" in frame.columns:
            mask = query["true_in_overlap"].to_numpy(dtype=bool)
            if not mask.all():
                overlap[spec.cohort_id] = mask
        wdf = world_cache[spec.corpus_key]
        if wdf is not None:
            absent = [p for p in spec.query_ids if p not in wdf.index]
            if absent:
                raise HeldoutDataError(f"{spec.corpus_key}: {len(absent)} query rows are not in {WORLD_FILE}")
            ses = wdf.loc[list(spec.query_ids), "ses_barrier_score"].to_numpy(dtype=float)
            if spec.generator in ses_generators and not np.all(np.isfinite(ses)):
                raise HeldoutDataError(f"{spec.corpus_key}: ses_barrier_score is missing for some query rows")
            low_m = np.isfinite(ses) & (ses == 0.0)
            high_m = np.isfinite(ses) & (ses >= 2.0)
            if low_m.any():
                equity_strata.setdefault("equity_ses_low", {})[spec.cohort_id] = low_m
            if high_m.any():
                equity_strata.setdefault("equity_ses_high", {})[spec.cohort_id] = high_m
    return OracleBundle(truths=truths, identified=identified, metadata=metadata, hashes=hashes,
                        overlap=overlap, equity_strata=equity_strata)
