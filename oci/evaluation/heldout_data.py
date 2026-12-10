"""Read heldout_bench exports: model inputs before freezing, oracle truth after.

``heldout_bench`` (a separate top-level package that ``oci`` never imports)
writes each arm of the independent benchmark to files with this layout::

    INPUT_ROOT/{arm}/manifest.json
    INPUT_ROOT/{arm}/{generator}/{corpus}/patients.parquet    # inputs only
    INPUT_ROOT/{arm}/{generator}/{corpus}/context.json        # the clinical question
    INPUT_ROOT/{arm}/{generator}/{corpus}/episodes.json       # query rows and context draws
    INPUT_ROOT/{arm}/{generator}/{corpus}/labels/{dgp}.parquet  # context T/Y only

    ORACLE_ROOT/{arm}/{generator}/{corpus}/oracle/{dgp}.parquet  # true ITE, risks, propensity
    ORACLE_ROOT/{arm}/{generator}/{corpus}/oracle/{dgp}.json     # mechanism metadata

For the validation arm the oracle sits beside the inputs (``ORACLE_ROOT`` is
``INPUT_ROOT``). For the sealed test arms it lives under
``$OCI_HELDOUT_ORACLE_ROOT``, outside the repository.

:class:`HeldoutInputReader` reads only allow-listed input columns, checks every
file against the arm manifest, refuses oracle-like columns and query-row
labels, and records the hash of every file it parses. :func:`load_truths`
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
#: Columns of ``patients.parquet`` a method may see.
INPUT_COLUMNS = ("patient_id", "clinical_text", "notes", "labs", "encounters", "vitals", "pros")
#: Column-name prefixes that never appear in input files.
FORBIDDEN_PREFIXES = ("true_", "oracle_", "doc_", "ground_truth", "latent_")
LABEL_COLUMNS = ("patient_id", "treatment", "outcome")
ORACLE_REQUIRED = ("patient_id", "true_ite")
ORACLE_OPTIONAL = ("true_y0", "true_y1", "true_prop", "true_ite_identified", "true_in_overlap")
#: Arms scored by each ``--tier`` of the sealed evaluator.
TIER_ARMS: Mapping[str, tuple[str, ...]] = {
    "pilot": ("pilot",),
    "validation": ("validation",),
    "test": ("test_iid", "test_shift"),
}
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


def _check_columns(columns: Iterable[str], where: str) -> None:
    bad = [c for c in columns if str(c).lower().startswith(FORBIDDEN_PREFIXES)]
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

    @property
    def corpus_key(self) -> str:
        """The bootstrap cluster (one rendered text corpus)."""

        return f"{self.arm}/{self.generator}/{self.corpus}"

    @property
    def dgp_key(self) -> str:
        return f"{self.corpus_key}/{self.dgp}"

    @property
    def cohort_id(self) -> str:
        return f"{self.dgp_key}/n{self.n_ctx}"

    def labels(self) -> dict[str, Any]:
        """Grouping fields attached to every scored record."""

        return {"arm": self.arm, "generator": self.generator, "n_ctx": self.n_ctx}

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
    ) -> None:
        self.root = Path(root)
        self.arms = tuple(_check_id(a, "arm") for a in arms)
        self.allow_sealed = bool(allow_sealed)
        self.hashes: dict[str, str] = {}
        self._frozen = False
        self._manifests: dict[str, dict[str, Any]] = {}
        self._manifest_sha: dict[str, str] = {}
        self._patients: dict[str, pd.DataFrame] = {}
        self._episodes: dict[str, dict[str, Any]] = {}
        for arm in self.arms:
            path = self.root / arm / "manifest.json"
            data = self._read_raw(path)
            manifest = json.loads(data.decode("utf-8"))
            if manifest.get("schema_version") != EXPORT_SCHEMA:
                raise HeldoutDataError(f"{path}: schema {manifest.get('schema_version')!r}")
            if manifest.get("arm") != arm:
                raise HeldoutDataError(f"{path}: manifest is for arm {manifest.get('arm')!r}")
            self._manifests[arm] = manifest
            self._manifest_sha[arm] = _sha256(data)

    def worker_args(self) -> tuple[str, dict[str, Any]]:
        """``(factory, kwargs)`` that rebuild this reader in a worker process."""

        return (
            "oci.evaluation.heldout_data:HeldoutInputReader",
            {"root": str(self.root), "arms": list(self.arms), "allow_sealed": self.allow_sealed},
        )

    # -- file access -----------------------------------------------------

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> dict[str, str]:
        """Close the reader; oracle data may load only after this."""

        self._frozen = True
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

    def _episodes_for(self, arm: str, generator: str, corpus: str) -> dict[str, Any]:
        key = f"{arm}/{generator}/{corpus}"
        if key not in self._episodes:
            data = self._read_checked(arm, f"{generator}/{corpus}/episodes.json")
            episodes = json.loads(data.decode("utf-8"))
            if episodes.get("generator") != generator or episodes.get("corpus") != corpus:
                raise HeldoutDataError(f"{key}/episodes.json names another corpus")
            self._episodes[key] = episodes
        return self._episodes[key]

    def cohorts(self) -> list[CohortSpec]:
        specs: list[CohortSpec] = []
        for arm, generator, corpus in self.corpora():
            episodes = self._episodes_for(arm, generator, corpus)
            query = tuple(str(p) for p in episodes["query_ids"])
            if len(set(query)) != len(query):
                raise HeldoutDataError(f"{arm}/{generator}/{corpus}: duplicate query rows")
            for draw in episodes["draws"]:
                dgp = _check_id(draw["dgp"], "dgp")
                for cohort in draw["cohorts"]:
                    context = tuple(str(p) for p in cohort["context_ids"])
                    if set(context) & set(query):
                        raise HeldoutDataError(
                            f"{arm}/{generator}/{corpus}/{dgp}: context and query rows overlap"
                        )
                    if len(set(context)) != len(context):
                        raise HeldoutDataError(f"{arm}/{generator}/{corpus}/{dgp}: duplicate context rows")
                    specs.append(
                        CohortSpec(
                            arm=arm,
                            generator=generator,
                            corpus=corpus,
                            dgp=dgp,
                            n_ctx=int(cohort["n_ctx"]),
                            context_ids=context,
                            query_ids=query,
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

    def labels(self, spec: CohortSpec) -> pd.DataFrame:
        data = self._read_checked(spec.arm, f"{spec.generator}/{spec.corpus}/labels/{spec.dgp}.parquet")
        frame = pd.read_parquet(io.BytesIO(data))
        if tuple(frame.columns) != LABEL_COLUMNS:
            raise HeldoutDataError(f"{spec.dgp_key} labels have columns {list(frame.columns)}")
        frame = frame.assign(patient_id=frame["patient_id"].astype(str))
        if set(frame["patient_id"]) & set(spec.query_ids):
            raise HeldoutDataError(f"{spec.dgp_key} labels include query rows")
        for column in ("treatment", "outcome"):
            values = set(np.unique(frame[column].to_numpy(dtype=np.float64)))
            if not values <= {0.0, 1.0}:
                raise HeldoutDataError(f"{spec.dgp_key} {column} is not binary")
        return frame.set_index("patient_id")

    def inputs(self, spec: CohortSpec) -> CohortInputs:
        patients = self.patients(spec.arm, spec.generator, spec.corpus)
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
        if t.min() == t.max():
            raise HeldoutDataError(f"{spec.cohort_id}: the context has a single treatment arm")
        return CohortInputs(
            spec=spec,
            patients=patients.loc[rows].reset_index(drop=True),
            t_ctx=t,
            y_ctx=y,
            question=self.question(spec.arm, spec.generator, spec.corpus),
        )


@dataclass(frozen=True)
class OracleBundle:
    """Truths per cohort, the identified-estimand truths, overlap masks, and DGP metadata.

    ``identified`` holds the cohorts whose identified ITE differs from the true
    ITE (the MNAR and latent cells). ``overlap`` maps a cohort to its query
    rows' ``true_in_overlap`` mask when some query row lies outside overlap
    (the structural-positivity cells).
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
) -> OracleBundle:
    """Oracle truth for every cohort, after the predictions are frozen.

    ``frozen_digest`` is the digest recorded at freeze time and
    ``verified_digest`` the digest recomputed from the files on disk; they must
    match, and ``reader`` must already be closed.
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
            wpath = base / "world.parquet"
            if wpath.is_file():
                assert_not_test_tier(wpath, allow_sealed=allow_sealed)
                wdata = wpath.read_bytes()
                wdf = pd.read_parquet(io.BytesIO(wdata))
                if "patient_id" in wdf.columns and "ses_barrier_score" in wdf.columns:
                    wdf = wdf.assign(patient_id=wdf["patient_id"].astype(str)).set_index("patient_id")
                    world_cache[spec.corpus_key] = wdf
                else:
                    world_cache[spec.corpus_key] = None
            else:
                world_cache[spec.corpus_key] = None

        frame = cache[spec.dgp_key]
        query = frame.loc[list(spec.query_ids)]
        context = frame.loc[list(spec.context_ids)]

        def column(name: str) -> np.ndarray | None:
            return query[name].to_numpy(dtype=np.float64) if name in query.columns else None

        truths[spec.cohort_id] = CohortTruth(
            cohort_id=spec.cohort_id,
            true_ite=query["true_ite"].to_numpy(dtype=np.float64),
            true_y0=column("true_y0"),
            true_y1=column("true_y1"),
            true_prop=column("true_prop"),
            ate_target=float(context["true_ite"].mean()),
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
            )
        if "true_in_overlap" in frame.columns:
            mask = query["true_in_overlap"].to_numpy(dtype=bool)
            if not mask.all():
                overlap[spec.cohort_id] = mask
        wdf = world_cache[spec.corpus_key]
        if wdf is not None:
            ses = wdf.loc[list(spec.query_ids), "ses_barrier_score"].to_numpy(dtype=float)
            low_m = np.isfinite(ses) & (ses == 0.0)
            high_m = np.isfinite(ses) & (ses >= 2.0)
            if low_m.any():
                equity_strata.setdefault("equity_ses_low", {})[spec.cohort_id] = low_m
            if high_m.any():
                equity_strata.setdefault("equity_ses_high", {})[spec.cohort_id] = high_m
    return OracleBundle(truths=truths, identified=identified, metadata=metadata, hashes=hashes,
                        overlap=overlap, equity_strata=equity_strata)
