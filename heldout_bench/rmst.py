"""Writer-free RMST validation on completed unsealed baseline records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from causal_programs.rmst import CENSORING, PATTERNS, horizon_days
from . import registry
from .contexts import CONTEXTS
from .export import (
    ExportError, REPO_ROOT, _atomic_write, _draw_options, _json_bytes, _read_completed, _write_draw,
    arm_paths, build_prestructured_tabular, code_tree_sha256, corpus_regimes, finalize_arm,
    sha256_bytes, verify_arm,
)
from .schema import SEALED_MARKER, TABULAR_SIDECAR_FILE

DEFAULT_DESIGN = REPO_ROOT / "benchmarks/rmst_validation_v1.json"


def designs(config, index=0):
    """Permute a full factorial block. Rotate draws across independent worlds."""
    if (config["schema"] != "rmst_validation_v1" or config["estimand"] != "rmst_treated_minus_control_days"
            or config["time_origin"] != "treatment_index" or config["endpoint"] != "single_absorbing_event"):
        raise ExportError("Incompatible RMST design")
    if not set(config["patterns"]) <= set(PATTERNS) or not set(config["censoring"]) <= set(CENSORING):
        raise ExportError("Unknown event or observation process")
    for key in ("horizons_days", "patterns", "censoring"):
        if not config[key] or len(set(config[key])) != len(config[key]):
            raise ExportError(f"Empty or duplicate RMST design values in {key}")
    # Even small corpora see each horizon once per block of three draws.
    rng = np.random.default_rng([config["seed"], index])
    blocks = []
    for h in config["horizons_days"]:
        block = [dict(horizon=horizon_days(h), pattern=p, censoring=c)
                 for p in config["patterns"] for c in config["censoring"]]
        rng.shuffle(block)
        blocks.append(block)
    return [group[i] for group in zip(*blocks, strict=True) for i in rng.permutation(len(blocks))]


def relabel(source_root, output_root, *, arm="validation", config_path=DEFAULT_DESIGN, n_simulated=200_000):
    """Use existing patient IDs, histories and modality-specific worlds. No writer client."""
    if arm not in ("pilot", "validation"):
        raise ExportError("Only unsealed pilot and validation arms can be relabeled")
    src = arm_paths(arm, Path(source_root).resolve())
    dst = arm_paths(arm, Path(output_root).resolve())
    for path in (src.input_dir.resolve(), dst.input_dir.resolve(), Path(config_path).resolve()):
        if any((p / SEALED_MARKER).is_file() for p in (path, *path.parents)):
            raise ExportError("RMST relabeling requires unsealed paths")
    if src.input_dir in dst.input_dir.parents or dst.input_dir.exists():
        raise ExportError("Use a fresh, separate output root")
    raw = Path(config_path).read_bytes()
    config = json.loads(raw)
    designs(config)
    tab, hints = config["include_prestructured_tabular"], config["include_role_hints"]
    options = _draw_options(("rmst",), tab, hints)
    verify_arm(src)
    manifest_bytes = (src.input_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["arm"] != arm:
        raise ExportError("Source arm mismatch")
    registered = {name: (idx, context) for idx, context, name in registry.ARMS[arm].corpora()}
    entropy = registry.entropy_for(arm)
    dst.input_dir.mkdir(parents=True, exist_ok=False)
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
            tab_rng = np.random.default_rng([entropy & 0xffffffff, idx, registry.GENERATOR_CODES[gen], 0x5441424C])
            df = build_prestructured_tabular(table, gen, context, tab_rng)
            df.to_parquet(out / TABULAR_SIDECAR_FILE, index=False)
            tab_cols = list(df.columns)
        grid = designs(config, idx)
        schedule = registry.draw_schedule(arm, gen)
        rng = registry.rng(entropy, arm, gen, idx, "mechanism", 10_000)
        schedule = [schedule[i] for i in rng.permutation(len(schedule))]
        regimes = corpus_regimes(len(schedule), rng)
        draws = []
        for k, ((mechanism, cell), regime) in enumerate(zip(schedule, regimes, strict=True)):
            draws.append(_write_draw(
                arm, gen, idx, name, k, mechanism, cell, regime, table=table, context=CONTEXTS[context],
                ids=ids, pool_ids=pool, entropy=entropy, paths=dst, n_simulated=n_simulated,
                outcome_type="rmst", rmst_design=grid[k % len(grid)], tabular_columns=tab_cols,
                include_role_hints=hints))
        _atomic_write(out / "episodes.json", _json_bytes(dict(generator=gen, corpus=name,
                                                            query_ids=query, draws=draws)))
        for key in ("supplement_draws", "program_draws"):
            summary.pop(key, None)
        summary.update(options, draws=len(draws), code_sha256=code_tree_sha256(),
                       source_manifest_sha256=sha256_bytes(manifest_bytes), design_sha256=sha256_bytes(raw),
                       source_world_sha256=sha256_bytes(world_file.read_bytes()), relabel_writer_calls=0)
        _atomic_write(out / "corpus.json", _json_bytes(summary))
    finalize_arm(dst)
    return verify_arm(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--arm", choices=("pilot", "validation"), default="validation")
    parser.add_argument("--config-path", default=DEFAULT_DESIGN, type=Path)
    print(json.dumps(relabel(**vars(parser.parse_args()))))
