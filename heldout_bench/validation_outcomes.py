"""Writer-free endpoint validation on completed unsealed baseline records."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import uuid

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import registry
from .contexts import CONTEXTS
from .export import (
    ExportError, _atomic_write, _draw_options, _json_bytes, _read_completed, _write_draw,
    arm_paths, build_prestructured_tabular, code_tree_sha256, corpus_regimes, finalize_arm,
    sha256_bytes, verify_arm,
)
from .schema import SEALED_MARKER, TABULAR_SIDECAR_FILE


def _limit_worker_threads():
    from threadpoolctl import threadpool_limits

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    threadpool_limits(limits=1)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _hashes(directory):
    return {str(p.relative_to(directory)): _sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def relabel(source_root, output_root, *, endpoint, designs, arm, config_path, n_simulated, jobs=1, resume=False):
    """Use existing patient IDs, histories and modality-specific worlds. No writer client."""
    if endpoint not in ("rmst", "continuous"):
        raise ExportError("Unknown endpoint")
    if arm not in ("pilot", "validation"):
        raise ExportError("Only unsealed pilot and validation arms can be relabeled")
    src = arm_paths(arm, Path(source_root).resolve())
    dst = arm_paths(arm, Path(output_root).resolve())
    for path in (src.input_dir.resolve(), dst.input_dir.resolve(), Path(config_path).resolve()):
        if any((p / SEALED_MARKER).is_file() for p in (path, *path.parents)):
            raise ExportError("Endpoint relabeling requires unsealed paths")
    if (src.input_dir.resolve() == dst.input_dir.resolve()
            or src.input_dir.resolve() in dst.input_dir.resolve().parents
            or dst.input_dir.resolve() in src.input_dir.resolve().parents
            or (dst.input_dir.exists() and not resume)):
        raise ExportError("Use a fresh, separate output root")
    if not isinstance(jobs, int) or jobs < 1:
        raise ExportError("The number of jobs must be positive")
    if not isinstance(n_simulated, int) or n_simulated <= 0:
        raise ExportError("The projection sample size must be positive")
    raw = Path(config_path).read_bytes()
    config = json.loads(raw)
    if endpoint == "rmst" and "paired_log_hr" in config:
        raise ExportError("Paired PH controls are for tabular validation")
    try:
        designs(config)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc
    tab, hints = config["include_prestructured_tabular"], config["include_role_hints"]
    options = _draw_options((endpoint,), tab, hints)
    verify_arm(src)
    manifest_bytes = (src.input_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["arm"] != arm or not manifest["corpora"]:
        raise ExportError("Source arm mismatch")
    registered = {name: (idx, context) for idx, context, name in registry.ARMS[arm].corpora()}
    entropy = registry.entropy_for(arm)
    design_file = dst.input_dir.parent / "design.json"
    if design_file.exists() and design_file.read_bytes() != raw:
        raise ExportError("The destination already uses another validation design")
    # Check documentation versions and pin the unsealed worlds separately.
    # The input manifest intentionally excludes oracle files.
    worlds, tasks = {}, []
    for entry in manifest["corpora"]:
        gen, name = entry["generator"], entry["corpus"]
        if name not in registered or gen not in registry.GENERATOR_CODES or f"{gen}/{name}" in worlds:
            raise ExportError("Unknown or duplicate validation corpus")
        _read_completed(src.corpus_input(gen, name) / "corpus.json")
        worlds[f"{gen}/{name}"] = _sha(src.corpus_oracle(gen, name) / "world.parquet")
        idx, context = registered[name]
        grid = designs(config, idx, generator_code=registry.GENERATOR_CODES[gen])
        inputs = {f: manifest["files"][f"{gen}/{name}/{f}"]["sha256"]
                  for f in ("patients.parquet", "context.json", "episodes.json", "corpus.json")}
        if tab and (src.corpus_input(gen, name) / TABULAR_SIDECAR_FILE).is_file():
            inputs[TABULAR_SIDECAR_FILE] = manifest["files"][f"{gen}/{name}/{TABULAR_SIDECAR_FILE}"]["sha256"]
        tasks.append((gen, name, idx, context, grid, inputs))
    law = Path(importlib.import_module(f"causal_programs.{endpoint}").__file__)
    recipe = dict(arm=arm, endpoint=endpoint, projection_patients=n_simulated,
                  source_manifest_sha256=sha256_bytes(manifest_bytes), design_sha256=sha256_bytes(raw),
                  worlds=worlds, code_sha256=code_tree_sha256(), law_sha256=_sha(law))
    journal = dst.input_dir.parent / (".relabel-" + arm)
    journal.mkdir(exist_ok=True, parents=True)

    with (journal / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = journal / "recipe.json"
        if record.exists():
            if not resume or json.loads(record.read_text()) != recipe:
                raise ExportError("Resume needs the same source, worlds, design, code and projection size")
        elif dst.input_dir.exists():
            raise ExportError("Cannot resume a directory without a relabeling recipe")
        else:
            _atomic_write(record, _json_bytes(recipe))
        _atomic_write(design_file, raw)
        dst.input_dir.mkdir(exist_ok=True)
        work = journal / "pending"
        # A corpus is published by one rename after its inputs, oracle and
        # checksums are written. A retry only repeats interrupted corpora.
        tmp = replace(dst, input_dir=work, oracle_dir=work)
        todo = []
        for gen, name, idx, context, grid, inputs in tasks:
            published = dst.corpus_input(gen, name)
            receipt = journal / gen / (name + ".json")
            if published.exists():
                if not receipt.is_file() or _hashes(published) != json.loads(receipt.read_text()):
                    raise ExportError(f"Damaged completed corpus {gen}/{name}")
                continue
            todo.append((src, tmp, dst, gen, name, idx, context, grid, entropy, options, recipe, inputs, receipt))
        if (dst.input_dir / "manifest.json").exists():
            if todo:
                raise ExportError("Finalized destination has missing corpora")
            return verify_arm(dst)
        if jobs == 1:
            for task in todo:
                _relabel_one(*task)
        elif todo:
            # Only paths, configuration and fixed seeds cross the process boundary.
            with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_limit_worker_threads) as pool:
                for future in as_completed([pool.submit(_relabel_one, *task) for task in todo]):
                    future.result()
        if (code_tree_sha256() != recipe["code_sha256"] or _sha(law) != recipe["law_sha256"]
                or _sha(src.input_dir / "manifest.json") != recipe["source_manifest_sha256"]):
            raise ExportError("Source or generator changed during relabeling")
        finalize_arm(dst)
        return verify_arm(dst)


def _relabel_one(src, dst, final, gen, name, idx, context, grid, entropy, options, recipe, inputs, receipt):
    arm = src.arm
    endpoint = recipe["endpoint"]
    tab = options["draw_options"]["include_prestructured_tabular"]
    hints = options["draw_options"]["include_role_hints"]
    n_simulated = recipe["projection_patients"]
    base, out = src.corpus_input(gen, name), dst.corpus_input(gen, name)
    summary = _read_completed(base / "corpus.json")
    query = json.loads((base / "episodes.json").read_text())["query_ids"]
    world_file = src.corpus_oracle(gen, name) / "world.parquet"
    world = pd.read_parquet(world_file)
    ids = world["patient_id"].tolist()
    pool = sorted(set(ids) - set(query))
    patients = pq.read_table(base / "patients.parquet", columns=["patient_id"])["patient_id"].to_pylist()
    if (len(set(ids)) != len(ids) or sorted(ids) != sorted(patients)
            or set(world.loc[world["is_query"], "patient_id"]) != set(query)
            or len(set(query)) != len(query) or len(query) != summary["query"] or len(pool) != summary["pool"]
            or summary["context"] != context):
        raise ExportError(f"{gen}/{name} patient split or study context mismatch")
    table = world.drop(columns="is_query")
    if out.exists():
        # Only the private staging directory can contain unfinished data.
        # Move it aside, avoiding stale draws and half-written temp files.
        out.rename(out.with_name(f".interrupted-{name}-{uuid.uuid4().hex}"))
    out.mkdir(parents=True)
    shutil.copyfile(base / "patients.parquet", out / "patients.parquet")
    # One question per corpus, potentially several RMST horizons per corpus.
    # The source question names a binary event and its own fixed time window.
    question = json.loads((base / "context.json").read_bytes())
    question["outcome"] = (
        "restricted mean event-free time in days at the horizon specified for each draw"
        if endpoint == "rmst" else "simulated continuous response in study-specific units"
    )
    _atomic_write(out / "context.json", _json_bytes(question))
    oracle = dst.corpus_oracle(gen, name)
    oracle.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(world_file, oracle / "world.parquet")
    tab_cols = None
    if tab:
        # Use the same observed table across endpoints, including the
        # masks. Without an existing sidecar, match the exporter's seed.
        saved_table = base / TABULAR_SIDECAR_FILE
        if saved_table.is_file():
            shutil.copyfile(saved_table, out / TABULAR_SIDECAR_FILE)
            tab_cols = pq.read_schema(saved_table).names
        else:
            seed = [entropy & 0xffffffff, idx]
            if gen != "longitudinal":
                seed.append(registry.GENERATOR_CODES[gen])
            tab_rng = np.random.default_rng([*seed, 0x5441424C])
            df = build_prestructured_tabular(table, gen, context, tab_rng)
            df.to_parquet(out / TABULAR_SIDECAR_FILE, index=False)
            tab_cols = list(df.columns)
    schedule = registry.draw_schedule(arm, gen)
    rng = registry.rng(entropy, arm, gen, idx, "mechanism", 10_000)
    schedule = [schedule[i] for i in rng.permutation(len(schedule))]
    regimes = corpus_regimes(len(schedule), rng)
    draws = []
    for k, ((mechanism, cell), regime) in enumerate(zip(schedule, regimes, strict=True)):
        draws.append(_write_draw(
            arm, gen, idx, name, k, mechanism, cell, regime, table=table, context=CONTEXTS[context],
            ids=ids, pool_ids=pool, entropy=entropy, paths=dst, n_simulated=n_simulated,
            outcome_type=endpoint, tabular_columns=tab_cols, include_role_hints=hints,
            **{f"{endpoint}_design": grid[k % len(grid)]}))
    _atomic_write(out / "episodes.json", _json_bytes(dict(generator=gen, corpus=name,
                                                        query_ids=query, draws=draws)))
    for key in ("supplement_draws", "program_draws"):
        summary.pop(key, None)
    summary.update(options, draws=len(draws), code_sha256=recipe["code_sha256"],
                   source_manifest_sha256=recipe["source_manifest_sha256"], design_sha256=recipe["design_sha256"],
                   source_world_sha256=recipe["worlds"][f"{gen}/{name}"], relabel_writer_calls=0,
                   projection_patients=n_simulated)
    _atomic_write(out / "corpus.json", _json_bytes(summary))
    hashes = _hashes(out)
    for f, expected in inputs.items():
        actual = _sha(base / f) if f in ("episodes.json", "corpus.json", "context.json") else hashes[f]
        if actual != expected:
            raise ExportError(f"Input changed for {gen}/{name}/{f}")
    if hashes["oracle/world.parquet"] != summary["source_world_sha256"]:
        raise ExportError(f"World changed for {gen}/{name}")
    _atomic_write(receipt, _json_bytes(hashes))
    target = final.corpus_input(gen, name)
    target.parent.mkdir(exist_ok=True, parents=True)
    out.rename(target)
    print(f"Relabeled {gen}/{name} ({len(draws)} {endpoint} draws)", file=sys.stderr, flush=True)
