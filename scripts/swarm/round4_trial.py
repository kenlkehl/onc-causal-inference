"""Read-only verification of the retired Round 4 evidence.

Use verify to authenticate the published evidence. Pass --archive to authenticate
the original source export too. For full numerical replay see verify.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from docs.swarm.round4 import integrity
from scripts.swarm.round4_factual import (
    CONFIG,
    METHODS,
    SEED,
    clean,
    read_prediction,
    sha,
    stripped,
)

# Retain the interface used by the published summary and public probes.
__all__ = [
    "CONFIG",
    "METHODS",
    "SEED",
    "cases",
    "model_fingerprint",
    "name",
    "new_file",
    "read_prediction",
    "roster",
    "score",
    "sha",
    "stripped",
    "verify_inventory",
]

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/swarm/round4/plan.md"
DRAWS = (0, 1)


RETIRED = "R6 is permanently retired. Only verification is available."


def new_file(path, obj):
    with path.open("x") as f:
        json.dump(clean(obj), f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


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


def code_inventory(root=ROOT):
    """Inventory the archive scope, including tests, protocol and audit scripts.

    An export from 82949bab contains no result files. In a current checkout this
    also inventories the later reporting and verification material.
    """
    files = {"pyproject.toml": integrity.file_hash(root / "pyproject.toml")}
    for name in ("oci", "benchmarks", "scripts", "tests", "docs/swarm/round4"):
        files.update(
            {f"{name}/{k}": v for k, v in integrity.inventory(root / name).items()}
        )
    return files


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
    raise RuntimeError(RETIRED)


def launch(out, inputs, expected, jobs):
    raise RuntimeError(RETIRED)


def check_seal(out, expected):
    if expected != integrity.SEAL or integrity.file_hash(out / "seal.json") != expected:
        raise ValueError("Unexpected historical seal")
    seal = json.loads((out / "seal.json").read_bytes())
    if seal["revision"] != integrity.REVISION:
        raise ValueError("Unexpected historical revision")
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


def score(out, expected, frozen, verify, *, archive=None):
    """Check publication bytes without running today's estimators or scorer."""
    if not verify:
        raise RuntimeError(RETIRED)
    if frozen != integrity.FROZEN:
        raise ValueError("Unexpected historical prediction index")
    seal = check_seal(out, expected)
    integrity.verify_evidence(out)
    verify_inventory(out, seal, expected, frozen)
    if archive is not None:
        if integrity.digest(code_inventory(archive)) != integrity.ARCHIVE:
            raise ValueError("Archive differs from the frozen trial sources")
        print("Verified archive", integrity.REVISION)
    print("Verified Round 4 publication", integrity.FILES["scores.json"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("verify",), help=RETIRED)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seal", default=integrity.SEAL)
    ap.add_argument("--frozen", default=integrity.FROZEN)
    ap.add_argument(
        "--archive", type=Path, help="Clean source export described in verify.md"
    )
    args = ap.parse_args()
    score(args.out, args.seal, args.frozen, True, archive=args.archive)
