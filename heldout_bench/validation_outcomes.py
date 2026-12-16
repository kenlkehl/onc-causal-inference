"""Writer-free endpoint validation on completed unsealed baseline records."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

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


def relabel(source_root, output_root, *, endpoint, designs, arm, config_path, n_simulated):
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
    if src.input_dir in dst.input_dir.parents or dst.input_dir.exists():
        raise ExportError("Use a fresh, separate output root")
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
    if manifest["arm"] != arm:
        raise ExportError("Source arm mismatch")
    registered = {name: (idx, context) for idx, context, name in registry.ARMS[arm].corpora()}
    entropy = registry.entropy_for(arm)
    design_file = dst.input_dir.parent / "design.json"
    if design_file.exists() and design_file.read_bytes() != raw:
        raise ExportError("The destination already uses another validation design")
    dst.input_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write(design_file, raw)
    for entry in manifest["corpora"]:
        gen, name = entry["generator"], entry["corpus"]
        if name not in registered or gen not in registry.GENERATOR_CODES:
            raise ExportError("Unknown validation corpus")
        idx, context = registered[name]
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
        out.mkdir(parents=True)
        for f in ("patients.parquet", "context.json"):
            shutil.copyfile(base / f, out / f)
        oracle = dst.corpus_oracle(gen, name)
        oracle.mkdir(parents=True)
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
        grid = designs(config, idx, generator_code=registry.GENERATOR_CODES[gen])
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
        summary.update(options, draws=len(draws), code_sha256=code_tree_sha256(),
                       source_manifest_sha256=sha256_bytes(manifest_bytes), design_sha256=sha256_bytes(raw),
                       source_world_sha256=sha256_bytes(world_file.read_bytes()), relabel_writer_calls=0,
                       projection_patients=n_simulated)
        _atomic_write(out / "corpus.json", _json_bytes(summary))
    finalize_arm(dst)
    return verify_arm(dst)
