"""Paired Round 4 synthetic trial. Restore the frozen source archive to verify results.

The committed one-shot runner is closed by the presence of the published seal.
Use 'verify' to check existing evidence without fitting another estimator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from scripts.swarm.round4_factual import (
    CONFIG,
    METHODS,
    SEED,
    canonical,
    clean,
    export_input,
    load_input,
    read_prediction,
    sha,
    stripped,
)

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/swarm/round4/plan.md"
DRAWS = (0, 1)


def now():
    return datetime.now(UTC).isoformat()


def new_file(path, obj):
    with path.open("x") as f:
        json.dump(clean(obj), f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def fingerprint(truth):
    # Preserve the distinction between unavailable, infinite and undefined
    # diagnostics in the fingerprint. No non-finite JSON is emitted to disk.
    payload = json.dumps(
        asdict(truth),
        sort_keys=True,
        separators=(",", ":"),
        default=lambda x: (
            x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)
        ),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def code_inventory():
    files = [PLAN, *ROOT.glob("scripts/__init__.py")]
    for folder in ("oci", "benchmarks", "scripts/swarm"):
        files.extend((ROOT / folder).rglob("*.py"))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def model_fingerprint():
    from oci.swarm_pipeline.neural_mil import (
        DEFAULT_CLINICAL_ENCODER_PATH,
        compute_encoder_weights_sha256,
        compute_tokenizer_sha256,
    )

    model = {
        "weights": compute_encoder_weights_sha256(DEFAULT_CLINICAL_ENCODER_PATH),
        "tokenizer": compute_tokenizer_sha256(DEFAULT_CLINICAL_ENCODER_PATH),
    }

    if not all(model.values()):
        raise ValueError("Missing frozen text model files")
    return model


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            k: version(k)
            for k in (
                "numpy",
                "scipy",
                "torch",
                "scikit-learn",
                "lightgbm",
                "transformers",
            )
        },
    }


def cases():
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r6_dgps import (
        compute_r6_sealed_eval_manifest,
        get_adversarial_healthcare_r6_sealed_eval_laws,
    )

    manifest = compute_r6_sealed_eval_manifest()["manifest_sha256"]
    laws = list(get_adversarial_healthcare_r6_sealed_eval_laws())
    if len(laws) != 8 or len({law.law_id for law in laws}) != 8:
        raise ValueError("Unexpected suite roster")
    items = {}
    for law in laws:
        for i in DRAWS:
            study, truth = law.sample_draw(i)
            study.validate()
            for k in ("mu0_q", "mu1_q", "cate_q", "prop_q"):
                v = np.asarray(getattr(truth, k))
                if v.shape != (study.n_q,) or not np.isfinite(v).all():
                    raise ValueError("Bad target array")
            if (
                study.n_ctx != truth.n_ctx
                or study.n_q != truth.n_q
                or study.outcome_type != truth.outcome_type
                or not np.allclose(
                    truth.mu1_q - truth.mu0_q, truth.cate_q, rtol=1e-10, atol=1e-10
                )
                or not np.isclose(
                    np.mean(truth.cate_q), truth.ate_query, rtol=1e-10, atol=1e-10
                )
                or (truth.prop_q < 0).any()
                or (truth.prop_q > 1).any()
                or not np.isfinite(
                    [truth.ate_pop, truth.ate_query, truth.outcome_scale]
                ).all()
                or truth.outcome_scale <= 0
            ):
                raise ValueError("Inconsistent study or oracle")
            x = stripped(study)
            info = {
                "key": x.input_digest(),
                "original": study.input_digest(),
                "target": fingerprint(truth),
                "law": law.law_id,
                "draw": i,
                "study_id": study.study_id,
                "stratum": law.identification_stratum,
            }
            if (
                info["key"] in items
                or study.study_id != truth.study_id
                or any(study.study_id == v[0]["study_id"] for v in items.values())
            ):
                raise ValueError("Duplicate or mismatched study")
            items[info["key"]] = (info, study, truth)
    return manifest, items


def prepare(out, inputs, revision):
    from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source

    if len(revision) != 40 or not all(c in "0123456789abcdef" for c in revision):
        raise ValueError("Full source commit required")
    check = audit_estimator_source(
        [ROOT / "oci/swarm_pipeline", ROOT / "scripts/swarm/round4_factual.py"]
    )
    if not check.passed:
        raise RuntimeError(check.violations)
    manifest, items = cases()
    out.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True, exist_ok=False)
    for key, (_, study, _) in items.items():
        export_input(study, inputs / f"{key}.npz")
    new_file(
        out / "seal.json",
        {
            "timestamp": now(),
            "revision": revision,
            "source": code_inventory(),
            "config": CONFIG,
            "seed": SEED,
            "methods": METHODS,
            "model": model_fingerprint(),
            "environment": environment(),
            "manifest": manifest,
            "roster": [items[k][0] for k in sorted(items)],
        },
    )
    print("Sealed", len(items), "studies", sha(out / "seal.json"))


def check_seal(out, expected):
    if sha(out / "seal.json") != expected:
        raise ValueError("Seal hash changed")
    seal = json.loads((out / "seal.json").read_text())
    if (
        seal["source"] != code_inventory()
        or seal["config"] != CONFIG
        or seal["seed"] != SEED
        or seal["methods"] != list(METHODS)
        or seal["model"] != model_fingerprint()
    ):
        raise ValueError("Frozen source, model or method settings changed")
    return seal


def roster(seal):
    return [
        (r["key"], method)
        for i, r in enumerate(seal["roster"])
        for method in (METHODS if i % 2 == 0 else METHODS[::-1])
    ]


def name(key, method):
    return f"{key}_{method}.npz"


def inventory(folder, seal):
    names = {name(k, m) for k, m in roster(seal)}
    if len(names) != 32 or {p.name for p in folder.iterdir()} != names:
        raise ValueError("Missing, duplicate or unexpected prediction artifacts")
    return {f: sha(folder / f) for f in sorted(names)}


def launch(out, inputs, expected, jobs):
    seal = check_seal(out, expected)
    if environment() != seal["environment"]:
        raise ValueError("Runtime changed")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    for r in seal["roster"]:
        key = r["key"]
        if load_input(inputs / f"{key}.npz").input_digest() != key:
            raise ValueError("Factual inputs changed")
    work = inputs.parent / "workers"
    work.mkdir()
    # No benchmark source, oracle or past evaluations in this process tree's
    # working directory. Each subprocess sees only a single input as argument.
    shutil.copytree(
        ROOT / "oci", work / "oci", ignore=shutil.ignore_patterns("__pycache__")
    )
    runner = work / "scripts/swarm/round4_factual.py"
    runner.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/swarm/round4_factual.py", runner)
    for path, checksum in seal["source"].items():
        if (path.startswith("oci/") or path.endswith("/round4_factual.py")) and sha(
            work / path
        ) != checksum:
            raise ValueError("Worker copy mismatch")
    folder = out / "predictions"
    folder.mkdir()
    new_file(out / "attempt.json", {"start": now(), "jobs": jobs, "seal": expected})
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LANG", "LD_LIBRARY_PATH")
        if k in os.environ
    }
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )

    def execute(pair):
        k, m = pair
        start = now()
        t = time.monotonic()
        with (work / (name(k, m) + ".log")).open("xb") as log:
            run = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(runner),
                    m,
                    str(inputs / f"{k}.npz"),
                    str(folder / name(k, m)),
                ],
                cwd=work,
                check=False,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        result = {
            "key": k,
            "method": m,
            "status": run.returncode,
            "start": start,
            "stop": now(),
            "elapsed": time.monotonic() - t,
        }
        print(result, flush=True)
        return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        runs = list(pool.map(execute, roster(seal)))
    new_file(out / "jobs.json", runs)
    if any(r["status"] for r in runs):
        raise RuntimeError("Technical failure. Inspect logs. No scores produced.")
    check_seal(out, expected)
    new_file(
        out / "frozen.json",
        {
            "stop": now(),
            "seal": expected,
            "files": inventory(folder, seal),
            "jobs": sha(out / "jobs.json"),
            "attempt": sha(out / "attempt.json"),
        },
    )
    print("Predictions frozen", sha(out / "frozen.json"))


def verify_inventory(out, seal, expected, frozen):
    if sha(out / "frozen.json") != frozen:
        raise ValueError("Prediction index changed")
    index = json.loads((out / "frozen.json").read_text())
    if (
        index["seal"] != expected
        or index["attempt"] != sha(out / "attempt.json")
        or index["jobs"] != sha(out / "jobs.json")
        or index["files"] != inventory(out / "predictions", seal)
    ):
        raise ValueError("Prediction inventory changed")
    jobs = json.loads((out / "jobs.json").read_text())
    if [(j["key"], j["method"]) for j in jobs] != roster(seal) or any(
        j["status"] for j in jobs
    ):
        raise ValueError("Incomplete prediction run")


def audit_release(row, p, t):
    """Disambiguate advisory abstentions and legacy zeros for undefined correlation."""
    withheld = bool(p.extra.get("point_estimate_withheld", False))
    if withheld and not row["abstained"]:
        raise ValueError("Inconsistent release flags")
    row["point_estimate_withheld"] = withheld
    row["advisory_only"] = bool(row["abstained"] and not withheld)
    row["returned_ate"] = None if withheld else float(p.ate)
    row["returned_interval"] = None if withheld else [p.ate_ci_low, p.ate_ci_high]
    if row["abstained"] or min(np.std(p.cate), np.std(t.cate_q)) <= 1e-10:
        row["ite_spearman"] = row["ite_r"] = None
    else:
        from scipy.stats import spearmanr

        row["ite_spearman"] = float(spearmanr(p.cate, t.cate_q).statistic)
        row["ite_r"] = float(np.corrcoef(p.cate, t.cate_q)[0, 1])


def score(out, expected, frozen, verify):
    seal = check_seal(out, expected)
    verify_inventory(out, seal, expected, frozen)
    from scripts.swarm.eval_multimodal_mil_baseline import _extract_record

    manifest, items = cases()
    if (
        manifest != seal["manifest"]
        or [items[k][0] for k in sorted(items)] != seal["roster"]
    ):
        raise ValueError("Roster or target mismatch")
    rows = []
    for k, m in roster(seal):
        meta, s, t = items[k]
        x = stripped(s)
        p, seconds = read_prediction(out / "predictions" / name(k, m), x, m)
        row = _extract_record(
            x,
            p,
            t,
            method_name=m,
            runtime_sec=seconds,
            peak_vram_gib=None,
            seed=SEED,
            estimator_config={**CONFIG, "use_centered_tensor": m == "centered"},
            identification_stratum=meta["stratum"],
            extra_meta={
                "law_id": meta["law"],
                "original_id": s.study_id,
                "draw_idx": meta["draw"],
            },
        )
        audit_release(row, p, t)
        bounds = t.metadata.get("manski_ate_bounds")
        row["reference_range"] = bounds
        row["contains_range"] = None
        if meta["stratum"] == "partial_id_stress":
            if (
                bounds is None
                or not bounds[0] - 1e-10 <= t.ate_pop <= bounds[1] + 1e-10
            ):
                raise ValueError("Invalid compatible range")
            interval = (
                row["manski_ate_bound"]
                if row["point_estimate_withheld"]
                else row["returned_interval"]
            )
            if interval is not None:
                row["contains_range"] = bool(
                    interval[0] <= bounds[0] + 1e-10
                    and interval[1] >= bounds[1] - 1e-10
                )
        if not row["abstained"]:
            row["width_over_scale"] = (p.ate_ci_high - p.ate_ci_low) / t.outcome_scale
            row["abs_bias_over_scale"] = abs(p.ate - t.ate_pop) / t.outcome_scale
            row["pehe_over_scale"] = row["pehe"] / t.outcome_scale
        arrays = p.extra.get("_oof_audit_arrays", {})
        if (
            s.outcome_type != "rmst"
            and not row["abstained"]
            and all(
                f"{prefix}{a}_oof" in arrays
                for prefix in ("alpha", "mu")
                for a in (0, 1)
            )
            and all(
                key in t.metadata
                for key in ("true_prop_ctx", "true_y1_ctx", "true_y0_ctx")
            )
        ):
            e = np.asarray(t.metadata["true_prop_ctx"])
            residual = [
                (1 - prob * arrays[f"alpha{a}_oof"])
                * (arrays[f"mu{a}_oof"] - t.metadata[f"true_y{a}_ctx"])
                for a, prob in enumerate((1 - e, e))
            ]
            row["empirical_remainder"] = float(np.mean(residual[1] - residual[0]))
        rows.append(row)
    verify_inventory(out, seal, expected, frozen)
    result = {"seal": expected, "frozen": frozen, "records": rows}
    if verify:
        if canonical(result) != canonical(
            json.loads((out / "scores.json").read_text())
        ):
            raise ValueError("Regenerated scores differ")
    else:
        new_file(out / "scores.json", result)
    print("Recomputed", len(rows), "records", sha(out / "scores.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("prepare", "predict", "score", "verify"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--seal")
    ap.add_argument("--frozen")
    ap.add_argument("--revision")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.phase in ("prepare", "predict") and (PLAN.parent / "seal.json").exists():
        ap.error("R6 has been consumed. Only verification remains available.")
    out = args.out.resolve()
    if args.phase == "prepare":
        prepare(out, args.inputs.resolve(), args.revision or "")
    elif args.phase == "predict":
        launch(out, args.inputs.resolve(), args.seal, args.jobs)
    else:
        score(out, args.seal, args.frozen, args.phase == "verify")
