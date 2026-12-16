"""Tabular held-out cohorts of the prior rounds: generation, reader, oracle, and methods.

Generation (:func:`generate_tabular`). Each accepted tabular spec gets ``draws_per_spec``
draws ``d00, d01, ...``. A draw simulates ``context_pool + query_rows`` rows in one call
of :func:`causal_programs.simulate` (so the in-sample calibration and the quantile knots
see every row), seeded by :func:`oci.evaluation.tiers.prior_round_seed` from the sealed
entropy, the round, the split, the spec hash, and the draw. The first ``context_pool``
rows are the context pool, the rest the query rows. Context cohorts take disjoint
consecutive blocks of the pool in increasing size (50, 100, 200, 400, 800 rows by
default); a size that no longer fits takes the first rows of the pool (2,000: the whole
pool). A cohort whose context has fewer than ``min_arm_rows`` rows in either arm, or
only one outcome value in either arm, is left out (counted in the manifest; the raw-X
causal forest cannot cross-fit such a context).

Visible layout (``artifacts/prior_rounds/round_NN/{val,test}/tabular/``; the test and
reserve directories carry a ``SEALED`` marker)::

    manifest.json                        # schema oci_prior_round_tabular_v1, file SHA-256s, cohorts
    {spec[:16]}/{draw}.npz               # X_pool (NaN = missing), t_pool, y_pool, X_query

Oracles (``true_ite``, ``true_y0``, ``true_y1``, ``true_propensity`` for pool then query
rows, and a JSON with the spec's tag, DL bucket, P, P bucket, cell, spec hash, and draw;
never the spec) go to ``artifacts/prior_rounds/round_NN/val/tabular_oracle/`` for val and to
``$OCI_HELDOUT_ORACLE_ROOT/prior_rounds/round_NN/oracle/tabular/`` for test (the reserve:
``.../prior_rounds/reserve/oracle/tabular/``).

:class:`TabularCohortReader` and :func:`load_tabular_truths` implement the duck-typed
reader, cohort-spec, and oracle-bundle interfaces of :mod:`oci.evaluation.sealed`.
Methods: :class:`TabularPFNRawMethod` (``SparseTabularCausalPFN`` on the raw columns with
their missingness masks) and the raw-X baseline suite (``kind: "baselines"`` with the
:func:`raw_featurizer`; the baselines impute, add missingness indicators, and
standardize on context rows only).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from causal_programs.schema import CELLS
from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth
from oci.evaluation.tiers import SEALED_MARKER, assert_not_test_tier, prior_round_seed

TABULAR_SCHEMA = "oci_prior_round_tabular_v1"
ORACLE_ARRAYS = ("true_ite", "true_y0", "true_y1", "true_propensity")
#: Oracle metadata keys (the spec itself is never written beside its cohorts). ``cell`` is the
#: program's ``causal_programs`` cell (always ``primary`` for round and reserve specs); the scorer
#: carries it into every record as ``dgp_cell``.
ORACLE_META_KEYS = ("kind", "spec_sha256", "draw", "tag", "dl_bucket", "p", "p_bucket", "cell")


class TabularDataError(ValueError):
    """A tabular cohort file is missing, altered, or crosses the input/oracle boundary."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def context_blocks(pool: int, sizes: Sequence[int]) -> list[tuple[int, int, int]]:
    """``(n_ctx, start, stop)`` per size: disjoint consecutive blocks while they fit, else
    the first ``n_ctx`` rows of the pool."""

    out = []
    cursor = 0
    for n in sorted(int(s) for s in sizes):
        if n > pool:
            raise ValueError(f"context size {n} exceeds the pool of {pool} rows")
        if cursor + n <= pool:
            out.append((n, cursor, cursor + n))
            cursor += n
        else:
            out.append((n, 0, n))
    return out


# ---------------------------------------------------------------------------
# Generation


def usable_context(
    t: np.ndarray,
    y: np.ndarray,
    min_arm: int,
    *,
    outcome_type: str = "binary",
    event: np.ndarray | None = None,
) -> bool:
    """At least ``min_arm`` rows in each arm, with usable outcome variation / events per arm."""
    if outcome_type in ("survival", "rmst"):
        if event is None:
            return False
        ev = np.asarray(event, dtype=np.float64)
        for arm in (0, 1):
            m = t == arm
            if int(m.sum()) < min_arm:
                return False
            ya = y[m]
            if not np.all(np.isfinite(ya)) or not np.all(ya > 0.0):
                return False
            if not np.isin(ev[m], [0, 1]).all():
                return False
            if outcome_type == "survival" and int((ev[m] > 0.5).sum()) < 2:
                return False
        return True
    if outcome_type == "continuous":
        for arm in (0, 1):
            ya = y[t == arm]
            if len(ya) < min_arm or not np.all(np.isfinite(ya)) or float(np.std(ya)) <= 1e-8:
                return False
        return True
    for arm in (0, 1):
        ya = y[t == arm]
        if len(ya) < min_arm or len(np.unique(ya)) < 2:
            return False
    return True


def generate_tabular(
    specs: Sequence[Mapping[str, Any]],
    *,
    input_dir: Path,
    oracle_dir: Path,
    entropy: str,
    round_number: int,
    split: str,
    draws: int,
    settings: Mapping[str, Any],
    sealed: bool,
    load_plugins=None,
    include_role_hints: bool = False,
    rmst_designs: Sequence[Mapping[str, Any]] | None = None,
    continuous_designs: Sequence[Mapping[str, Any]] | None = None,
    paired_log_hr: float | None = None,
) -> dict[str, Any]:
    """Write the cohorts of accepted tabular specs; returns counts and the manifest hash.

    ``specs`` are sealed spec records (``{"spec_sha256", "spec", "tag", "dl_bucket", "p",
    "p_bucket", "plugins"}``). ``load_plugins(record)`` is a context manager that registers
    a record's plugin operators while it is simulated.
    """

    import contextlib

    import causal_programs as cp

    if paired_log_hr is not None:
        # Baseline log risk is bounded by 2.5. Keep both arms inside the
        # simulator's ±6 bound so clipping cannot change a controlled ratio.
        if include_role_hints:
            raise TabularDataError("Paired RMST validation requires identical inputs without role hints")
        if (sealed or split != "val" or not rmst_designs or not np.isfinite(paired_log_hr)
                or not (0 < abs(paired_log_hr) <= 3.5)
                or any(d["pattern"] not in ("exponential", "weibull") for d in rmst_designs)):
            raise TabularDataError("Paired hazard controls require unsealed PH validation and 0 < abs(log HR) <= 3.5")
    if continuous_designs is not None:
        if sealed or split != "val" or rmst_designs is not None or not continuous_designs:
            raise TabularDataError("Continuous designs require a separate unsealed validation export")
        if include_role_hints:
            raise TabularDataError("Continuous validation uses unhinted inputs")
    if (input_dir / "manifest.json").exists():
        raise TabularDataError(f"{input_dir} already holds generated cohorts")
    input_dir.mkdir(parents=True, exist_ok=True)
    if sealed:
        marker = input_dir.parent / SEALED_MARKER
        if not marker.is_file():
            marker.write_text("sealed\n", encoding="utf-8")
    pool = int(settings["context_pool"])
    n_query = int(settings["query_rows"])
    min_arm = int(settings["min_arm_rows"])
    blocks = context_blocks(pool, settings["n_ctx_grid"])
    files: dict[str, dict[str, Any]] = {}
    listing: list[dict[str, Any]] = []
    skipped = 0
    # Complete one factorial cycle for a matched-control bank. Spread the
    # additional pairs evenly, retaining the original seeds and design cells.
    base_count = len(specs) * int(draws)
    extra = max(0, len(rmst_designs) - base_count) if paired_log_hr is not None else 0
    for spec_index, record in enumerate(sorted(specs, key=lambda r: r["spec_sha256"])):
        sha = record["spec_sha256"]
        short = sha[:16]
        cell = record["spec"].get("cell")
        if cell != "primary":
            raise TabularDataError(f"tabular spec {short} is not a primary-cell program; round cohorts are "
                                   "primary only")
        context = load_plugins(record) if load_plugins is not None else contextlib.nullcontext()
        with context:
            copies = 2 if paired_log_hr is not None else 1
            additions = range(spec_index, extra, len(specs))
            for k in range((int(draws) + len(additions)) * copies):
                draw = f"d{k:02d}"
                base_draw = k // copies
                seed = prior_round_seed(entropy, round_number, split, sha, base_draw)
                study = cp.simulate(record["spec"], pool + n_query, np.random.default_rng(seed),
                                    include_conversion_effect=bool(rmst_designs))
                if rmst_designs:
                    from causal_programs.rmst import draw_parameters, simulate_study

                    outcome_rng = np.random.default_rng([seed, 0x524D5354])
                    index = (spec_index * int(draws) + base_draw if base_draw < int(draws)
                             else base_count + additions[base_draw - int(draws)])
                    design = rmst_designs[index % len(rmst_designs)]
                    params = draw_parameters(outcome_rng, held_out=True, **design)
                    if paired_log_hr is not None:
                        # Pair covariates, assignment, baseline hazards, event shocks and censoring.
                        params["controlled_log_hr"] = float(paired_log_hr) if k % 2 else 0.
                        params["pair"] = base_draw
                    censor_score = None
                    if params["censoring"] == "covariate":
                        from causal_programs.rmst import observed_censor_score

                        reference = cp.simulate(record["spec"], 1024, np.random.default_rng([seed, 0x524546]))
                        by_name = {name: i for i, name in enumerate(reference["meta"]["column_names"])}
                        order = [by_name[name] for name in study["meta"]["column_names"]]
                        censor_score = observed_censor_score(
                            study["X"], study["M"], reference["roles"][order],
                            reference=reference["X"][:, order],
                        )
                    study = simulate_study(study, outcome_rng, params=params, censor_score=censor_score)
                elif continuous_designs:
                    from causal_programs.continuous import simulate_study

                    outcome_rng = np.random.default_rng([seed, 0x434F4E54])
                    design = continuous_designs[(spec_index * int(draws) + k) % len(continuous_designs)]
                    study = simulate_study(study, outcome_rng, design=design)
                X = np.asarray(study["X"], dtype=np.float32)
                M = np.asarray(study["M"], dtype=np.float32)
                X = np.where(M > 0, np.nan, X).astype(np.float32)
                t = np.asarray(study["t"], dtype=np.float32)
                otype = str(study.get("meta", {}).get("outcome_type", "binary"))
                # Preserve exact float64 follow-up times on RMST so non-dyadic horizons never
                # round above horizon_days in float32.
                y = np.asarray(study["y"], dtype=np.float64 if otype == "rmst" else np.float32)
                ev = np.asarray(study["event"], dtype=np.float32) if otype in ("survival", "rmst") else None
                rel = f"{short}/{draw}.npz"
                npz_payload: dict[str, np.ndarray] = {
                    "X_pool": X[:pool],
                    "t_pool": t[:pool],
                    "y_pool": y[:pool],
                    "X_query": X[pool:],
                }
                if ev is not None:
                    npz_payload["event_pool"] = ev[:pool]
                if include_role_hints and "roles" in study:
                    from oci.tabular_pfn.outcomes import sample_training_role_hints

                    rh = sample_training_role_hints(
                        np.asarray(study["roles"]),
                        np.random.default_rng([seed, 0x48494E54]),
                        prob=1.0,
                    )
                    if rh is not None:
                        npz_payload["role_hints"] = rh.astype(np.float32)
                data = _npz_bytes(**npz_payload)
                _atomic_write(input_dir / rel, data)
                files[rel] = {"sha256": _sha256(data), "bytes": len(data)}
                cohorts = []
                for n_ctx, start, stop in blocks:
                    if not usable_context(
                        t[start:stop],
                        y[start:stop],
                        min_arm,
                        outcome_type=otype,
                        event=None if ev is None else ev[start:stop],
                    ):
                        skipped += 1
                        continue
                    cohorts.append({"n_ctx": n_ctx, "start": start, "stop": stop})
                draw_entry: dict[str, Any] = {
                    "spec_sha256": sha,
                    "draw": draw,
                    "p": int(X.shape[1]),
                    "file": rel,
                    "cohorts": cohorts,
                }
                if otype != "binary":
                    draw_entry["outcome_type"] = otype
                if otype == "rmst":
                    draw_entry["horizon_days"] = study["meta"]["horizon_days"]
                if "role_hints" in npz_payload:
                    draw_entry["has_role_hints"] = True
                listing.append(draw_entry)
                oracle = _npz_bytes(**{name: np.asarray(study[name], dtype=np.float64) for name in ORACLE_ARRAYS})
                meta = {"kind": "tabular", "spec_sha256": sha, "draw": draw, "tag": record.get("tag"),
                        "dl_bucket": record.get("dl_bucket"), "p": int(X.shape[1]),
                        "p_bucket": record.get("p_bucket"), "cell": cell}
                if otype != "binary":
                    meta["outcome_type"] = otype
                    if otype == "continuous":
                        meta["outcome_scale"] = float(max(np.std(y[:pool], dtype=np.float64), 1e-4))
                        if continuous_designs:
                            meta["continuous"] = study["meta"]["continuous"]
                    elif otype == "rmst":
                        meta["outcome_scale"] = study["meta"]["horizon_days"]
                        meta["rmst"] = study["meta"]["rmst"]
                        meta["is_null_hte"] = study["meta"]["is_null_hte"]
                    elif otype == "survival":
                        meta["outcome_scale"] = 1.0
                _atomic_write(oracle_dir / short / f"{draw}.npz", oracle)
                _atomic_write(oracle_dir / short / f"{draw}.json",
                              json.dumps(meta, sort_keys=True).encode("utf-8"))
    manifest = {
        "schema_version": TABULAR_SCHEMA,
        "round": int(round_number),
        "split": split,
        "query_rows": n_query,
        "context_pool": pool,
        "files": files,
        "draws": listing,
        "skipped_cohorts": skipped,
    }
    data = json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8")
    _atomic_write(input_dir / "manifest.json", data)
    return {
        "specs": len(specs),
        "draws": len(listing),
        "cohorts": sum(len(d["cohorts"]) for d in listing),
        "skipped_cohorts": skipped,
        "manifest_sha256": _sha256(data),
    }


# ---------------------------------------------------------------------------
# Reader


@dataclass(frozen=True)
class TabularCohortSpec:
    """One scored tabular cohort: a context block of one draw of one spec."""

    split: str
    spec_sha256: str
    draw: str
    n_ctx: int
    start: int
    stop: int
    p: int
    file: str
    query_ids: tuple[str, ...]
    round_number: int = 0
    outcome_type: str = "binary"
    horizon_days: float | None = None

    @property
    def arm(self) -> str:
        return f"tabular_{self.split}"

    @property
    def generator(self) -> str:
        return "tabular"

    @property
    def corpus_key(self) -> str:
        """The spec hash: the bootstrap cluster (draws of one spec resample together)."""

        return self.spec_sha256

    @property
    def cluster_key(self) -> str:
        return self.spec_sha256

    @property
    def dgp_key(self) -> str:
        return f"{self.spec_sha256}/{self.draw}"

    @property
    def cohort_id(self) -> str:
        return f"tabular/{self.split}/r{self.round_number:02d}/{self.spec_sha256[:16]}/{self.draw}/n{self.n_ctx}"

    @property
    def context_ids(self) -> tuple[str, ...]:
        return tuple(f"c{i:05d}" for i in range(self.start, self.stop))

    def labels(self) -> dict[str, Any]:
        out = {"arm": self.arm, "generator": "tabular", "n_ctx": self.n_ctx, "p": self.p}
        if self.horizon_days is not None:
            out["horizon_days"] = self.horizon_days
        return out

    def seed(self) -> int:
        return int.from_bytes(hashlib.sha256(self.cohort_id.encode()).digest()[:4], "big")


@dataclass(frozen=True)
class TabularInputs:
    """Everything a method may use for one tabular cohort (``M`` marks missing cells)."""

    spec: TabularCohortSpec
    X_ctx: np.ndarray
    t_ctx: np.ndarray
    y_ctx: np.ndarray
    X_q: np.ndarray
    outcome_type: str = "binary"
    event_ctx: np.ndarray | None = None
    role_hints: np.ndarray | None = None
    role_hint_spec: Any = None

    @property
    def n_ctx(self) -> int:
        return int(self.X_ctx.shape[0])

    @property
    def M_ctx(self) -> np.ndarray:
        return (~np.isfinite(self.X_ctx)).astype(np.float32)

    @property
    def M_q(self) -> np.ndarray:
        return (~np.isfinite(self.X_q)).astype(np.float32)


class TabularCohortReader:
    """Reads one split's tabular inputs, checking every file against its manifest."""

    def __init__(self, root: str | Path, *, allow_sealed: bool = False, label: str | None = None) -> None:
        self.root = Path(root)
        self.allow_sealed = bool(allow_sealed)
        self.hashes: dict[str, str] = {}
        self._frozen = False
        self._cache: dict[str, dict[str, np.ndarray]] = {}
        data = self._read_raw(self.root / "manifest.json")
        manifest = json.loads(data.decode("utf-8"))
        if manifest.get("schema_version") != TABULAR_SCHEMA:
            raise TabularDataError(f"{self.root}/manifest.json: schema {manifest.get('schema_version')!r}")
        self._manifest = manifest
        self._manifest_sha = _sha256(data)
        self.split = str(manifest["split"])
        self.round_number = int(manifest.get("round", 0))
        self.label = label or f"tabular_{self.split}"
        self.arms = (self.label,)

    def worker_args(self) -> tuple[str, dict[str, Any]]:
        return ("oci.rounds.tabular:TabularCohortReader",
                {"root": str(self.root), "allow_sealed": self.allow_sealed, "label": self.label})

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> dict[str, str]:
        self._frozen = True
        return dict(self.hashes)

    def manifest_sha256(self) -> dict[str, str]:
        return {self.label: self._manifest_sha}

    def manifest(self, arm: str) -> Mapping[str, Any]:
        return self._manifest

    def _read_raw(self, path: Path) -> bytes:
        if self._frozen:
            raise RuntimeError("input reads are closed: oracle data may already be loaded")
        assert_not_test_tier(path, allow_sealed=self.allow_sealed)
        if not path.is_file():
            raise TabularDataError(f"missing tabular input file {path}")
        data = path.read_bytes()
        self.hashes[str(path.relative_to(self.root))] = _sha256(data)
        return data

    def cohorts(self) -> list[TabularCohortSpec]:
        n_query = int(self._manifest["query_rows"])
        query = tuple(f"q{i:05d}" for i in range(n_query))
        specs = []
        for entry in self._manifest["draws"]:
            entry_otype = str(entry.get("outcome_type", "binary"))
            entry_horizon = entry.get("horizon_days")
            if entry_otype == "rmst":
                from causal_programs.rmst import horizon_days as _validate_horizon

                try:
                    entry_horizon = _validate_horizon(entry_horizon)
                except ValueError as exc:
                    raise TabularDataError(f"{entry.get('draw', '?')}: {exc}") from exc
            for cohort in entry["cohorts"]:
                specs.append(TabularCohortSpec(
                    split=self.split, spec_sha256=str(entry["spec_sha256"]), draw=str(entry["draw"]),
                    n_ctx=int(cohort["n_ctx"]), start=int(cohort["start"]), stop=int(cohort["stop"]),
                    p=int(entry["p"]), file=str(entry["file"]), query_ids=query,
                    round_number=self.round_number,
                    outcome_type=entry_otype,
                    horizon_days=entry_horizon,
                ))
        ids = [s.cohort_id for s in specs]
        if len(set(ids)) != len(ids):
            raise TabularDataError("duplicate tabular cohort identifiers")
        return specs

    def _arrays(self, rel: str) -> dict[str, np.ndarray]:
        if rel not in self._cache:
            data = self._read_raw(self.root / rel)
            entry = self._manifest["files"].get(rel)
            if entry is None or entry.get("sha256") != _sha256(data):
                raise TabularDataError(f"{rel} does not match its manifest hash")
            with np.load(io.BytesIO(data), allow_pickle=False) as npz:
                required = {"X_pool", "t_pool", "y_pool", "X_query"}
                allowed = required | {"event_pool", "role_hints"}
                got = set(npz.files)
                if not required.issubset(got) or not got.issubset(allowed):
                    raise TabularDataError(f"{rel} holds unexpected arrays {sorted(npz.files)}")
                self._cache = {rel: {k: npz[k] for k in npz.files}}
        return self._cache[rel]

    def inputs(self, spec: TabularCohortSpec) -> TabularInputs:
        arrays = self._arrays(spec.file)
        rows = slice(spec.start, spec.stop)
        t = arrays["t_pool"][rows].astype(np.float64)
        if t.min() == t.max():
            raise TabularDataError(f"{spec.cohort_id}: the context has a single treatment arm")
        otype = spec.outcome_type
        ev = arrays["event_pool"][rows].astype(np.float64) if "event_pool" in arrays else None
        if otype in ("survival", "rmst") and ev is None:
            raise TabularDataError(f"{spec.cohort_id}: survival cohort missing event_pool")
        if otype == "rmst":
            from causal_programs.rmst import horizon_days

            u = arrays["y_pool"][rows].astype(np.float64)
            if not (np.isin(ev, [0, 1]).all() and np.isin(t, [0, 1]).all()
                    and ((u > 0) & (u <= horizon_days(spec.horizon_days))).all()):
                raise TabularDataError(f"{spec.cohort_id}: invalid RMST labels")
        rh = arrays["role_hints"].astype(np.float32) if "role_hints" in arrays else None
        return TabularInputs(
            spec=spec,
            X_ctx=arrays["X_pool"][rows].astype(np.float64),
            t_ctx=t,
            y_ctx=arrays["y_pool"][rows].astype(np.float64),
            X_q=arrays["X_query"].astype(np.float64),
            outcome_type=otype,
            event_ctx=ev,
            role_hints=rh,
        )


# ---------------------------------------------------------------------------
# Oracle


@dataclass(frozen=True)
class TabularOracleBundle:
    """Truths per cohort with the oracle metadata (``identified``, ``overlap``, and
    ``equity_strata`` are empty: tabular programs have no secondary estimands here; the
    metadata's ``cell`` must be a ``causal_programs`` cell)."""

    truths: dict[str, CohortTruth]
    identified: dict[str, CohortTruth]
    metadata: dict[str, dict[str, Any]]
    hashes: dict[str, str]
    overlap: dict[str, np.ndarray]
    equity_strata: dict[str, dict[str, np.ndarray]]


def load_tabular_truths(
    oracle_root: str | Path,
    specs: Sequence[TabularCohortSpec],
    *,
    frozen_digest: str,
    verified_digest: str,
    reader: Any,
    allow_sealed: bool = False,
) -> TabularOracleBundle:
    """Oracle truth for every tabular cohort, only after the predictions are frozen and the
    input reader is closed (as :func:`oci.evaluation.heldout_data.load_truths`)."""

    if not reader.frozen:
        raise RuntimeError("freeze the input reader before loading oracle data")
    if not frozen_digest or frozen_digest != verified_digest:
        raise RuntimeError("predictions are not frozen or no longer match their digest")
    root = Path(oracle_root)
    truths: dict[str, CohortTruth] = {}
    metadata: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    cache: dict[str, dict[str, np.ndarray]] = {}
    for spec in specs:
        if spec.dgp_key not in cache:
            base = root / spec.spec_sha256[:16]
            path = base / f"{spec.draw}.npz"
            assert_not_test_tier(path, allow_sealed=allow_sealed)
            data = path.read_bytes()
            hashes[str(path.relative_to(root))] = _sha256(data)
            with np.load(io.BytesIO(data), allow_pickle=False) as npz:
                cache[spec.dgp_key] = {k: npz[k] for k in ORACLE_ARRAYS}
            meta_path = base / f"{spec.draw}.json"
            raw = meta_path.read_bytes()
            hashes[str(meta_path.relative_to(root))] = _sha256(raw)
            meta = json.loads(raw.decode("utf-8"))
            if meta.get("spec_sha256") != spec.spec_sha256:
                raise TabularDataError(f"{meta_path} belongs to another spec")
            if meta.get("cell") not in CELLS:
                raise TabularDataError(f"{meta_path} has no valid cell (got {meta.get('cell')!r}); "
                                       "regenerate the split's tabular cohorts")
            metadata[spec.dgp_key] = {k: meta.get(k) for k in ORACLE_META_KEYS}
            if meta.get("outcome_type") and meta.get("outcome_type") != "binary":
                metadata[spec.dgp_key]["outcome_type"] = str(meta["outcome_type"])
            if meta.get("outcome_type") == "continuous" and "continuous" in meta:
                metadata[spec.dgp_key]["continuous"] = meta["continuous"]
            if meta.get("outcome_type") == "rmst":
                metadata[spec.dgp_key]["rmst"] = meta["rmst"]
                metadata[spec.dgp_key]["is_null_hte"] = meta["is_null_hte"]
            if meta.get("outcome_scale") is not None:
                metadata[spec.dgp_key]["outcome_scale"] = float(meta["outcome_scale"])
        arrays = cache[spec.dgp_key]
        n_total = arrays["true_ite"].shape[0]
        n_query = len(spec.query_ids)
        q = slice(n_total - n_query, n_total)
        if spec.stop > n_total - n_query:
            raise TabularDataError(f"{spec.cohort_id}: context rows overlap the query rows")
        ctx = slice(spec.start, spec.stop)
        otype = str(metadata[spec.dgp_key].get("outcome_type", spec.outcome_type))
        oscale = metadata[spec.dgp_key].get("outcome_scale")
        if otype != spec.outcome_type:
            raise TabularDataError("Endpoint mismatch between inputs and oracle")
        if "rmst" in (otype, spec.outcome_type) and (
            otype != spec.outcome_type or spec.horizon_days is None or spec.horizon_days != oscale
        ):
            raise TabularDataError("RMST horizon mismatch between inputs and oracle")
        truths[spec.cohort_id] = CohortTruth(
            cohort_id=spec.cohort_id,
            true_ite=arrays["true_ite"][q],
            true_y0=arrays["true_y0"][q],
            true_y1=arrays["true_y1"][q],
            true_prop=arrays["true_propensity"][q],
            ate_target=float(np.mean(arrays["true_ite"][ctx])),
            outcome_type=otype,
            outcome_scale=None if oscale is None else float(oscale),
        )
    return TabularOracleBundle(truths=truths, identified={}, metadata=metadata, hashes=hashes,
                               overlap={}, equity_strata={})


# ---------------------------------------------------------------------------
# Methods


class RawTabularFeaturizer:
    """The raw columns (NaN where missing) and their masks; the baselines' own
    context-only preprocessing imputes, adds indicators, and standardizes."""

    def identity(self) -> dict[str, Any]:
        return {"kind": "raw_tabular_v1"}

    def featurize(self, inputs: TabularInputs):
        return (np.asarray(inputs.X_ctx, dtype=np.float64), np.asarray(inputs.X_q, dtype=np.float64),
                inputs.M_ctx, inputs.M_q)


def raw_featurizer(**kwargs: Any) -> RawTabularFeaturizer:
    if kwargs:
        raise TypeError(f"raw_featurizer takes no settings, got {sorted(kwargs)}")
    return RawTabularFeaturizer()


class TabularPFNRawMethod:
    """``SparseTabularCausalPFN`` (a run's final ``checkpoint.pt``) on the raw columns with
    their missingness masks, with the cross-fitted AIPW interval of ``pfn_inference``."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "final", crossfit_folds: int = 5,
                 device: str | None = None, deterministic: bool = True) -> None:
        from oci.evaluation.pfn_inference import tabular_pfn_predictor
        from oci.evaluation.sealed_fm_methods import (
            _device,
            enable_determinism,
            load_tabular_pfn,
            repo_relative,
            sha256_file,
        )
        from oci.tabular_pfn.model import checkpoint_format_version

        self.name = name
        self.determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        self.model, saved, self.path = load_tabular_pfn(run_dir, checkpoint, self.device)
        self._identity = {
            "kind": "tabular_pfn_raw_x",
            "format_version": checkpoint_format_version(self.model.cfg),
            "checkpoint": repo_relative(self.path),
            "checkpoint_sha256": sha256_file(self.path),
            "checkpoint_step": int(saved["step"]),
            "model_config": saved["model"],
            "crossfit_folds": self.crossfit_folds,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **self.determinism,
        }
        self.predictor = tabular_pfn_predictor(self.model, self.device)

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def predict(self, inputs: TabularInputs) -> list[CohortPrediction]:
        from oci.evaluation.pfn_inference import tabular_pfn_predictor
        from oci.evaluation.sealed_fm_methods import _prediction

        X_ctx = np.asarray(inputs.X_ctx, dtype=np.float32)
        X_q = np.asarray(inputs.X_q, dtype=np.float32)
        predictor = (
            tabular_pfn_predictor(
                self.model,
                self.device,
                outcome_type=inputs.outcome_type,
                role_hints=inputs.role_hints,
            )
            if (inputs.outcome_type != "binary" or inputs.role_hints is not None)
            else self.predictor
        )
        return [_prediction(predictor, X_ctx, X_q, inputs, self.name, self.crossfit_folds,
                            M_ctx=inputs.M_ctx, M_q=inputs.M_q)]


def tabular_pfn_raw(*, name: str, **kwargs: Any) -> TabularPFNRawMethod:
    return TabularPFNRawMethod(name, **kwargs)
