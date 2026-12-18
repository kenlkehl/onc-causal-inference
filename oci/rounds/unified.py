"""Public profile and empirical novelty score for unified, fixed-distribution rounds.

The score counts active inputs and nonlinear operator families. No
query to validation, test or reserve outcomes enters this adapter.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from causal_programs.unified import UnifiedPrior as UnifiedPrior
from .config import RoundsError, sha256_file

RULE = "unified_structural_complexity_v2"
# The historical control stays pinned even in a new workspace that stages a unified round 1.
ROUND_ONE_CONTROL = "05f1c06688673f7a88b85d6049b63684f76f434d8f785ee730edc51bfd9ea599"


def is_unified(raw):
    return raw.get("schema") in ("unified_prior_v1", "unified_prior_v2")


def identity(library):
    from oci.tabular_pfn.unified_prior import generator_hashes

    return {
        "rule": RULE,
        "engine": generator_hashes(),
        "adapter": sha256_file(Path(__file__)),
        "library": library.sha256,
    }


def digest(library):
    return hashlib.sha256(
        json.dumps(identity(library), sort_keys=True).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Novelty:
    bits: float
    out_of_support: bool = False


def _complexity(sets, operators):
    # Shared units on generated mechanisms and submitted programs. Each
    # non-linear family counts once per equation. Repeating a transform or
    # appending unused columns cannot raise the score.
    return math.log2(1 + len(set.union(*sets))) + sum(
        math.log2(1 + len(inputs)) + math.log2(1 + len(set(ops) - {"linear"}))
        for inputs, ops in zip(sets, operators, strict=True)
        if inputs
    )


_FAMILIES = {
    "add": "linear",
    "wsum": "linear",
    "linear": "linear",
    "col": "linear",
    "missing": "linear",
    "const": "linear",
    "mul": "product",
    "tanh": "network",
    "if": "tree",
    "and": "tree",
    "or": "tree",
    "gt": "tree",
    "lt": "tree",
    "step": "threshold",
    "hinge_pos": "hinge",
    "hinge_neg": "hinge",
}


def _probe(expr, types):
    """Detect live references and operators on a deterministic public input panel."""
    from causal_programs.expr import evaluate, iter_refs
    from copy import deepcopy

    expr = deepcopy(expr)
    n = 512
    nodes = []

    def walk(node):
        nodes.append(node)
        for key in ("arg", "cond", "then", "else"):
            if key in node:
                walk(node[key])
        for arg in node.get("args", []):
            walk(arg)
        for term in node.get("terms", []):
            walk(term["e"])

    walk(expr)
    columns = {}
    refs = set(iter_refs(expr))
    for name in sorted({name for _, name in refs}):
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        levels = [
            int(node["level"])
            for node in nodes
            if node.get("name") == name and "level" in node
        ]
        if levels or types.get(name) in ("binary", "categorical", "ordinal"):
            k = max(
                2, max(levels, default=0) + 1, 4 if types.get(name) == "ordinal" else 0
            )
            x = rng.integers(k, size=n).astype(float)
        else:
            x = rng.standard_normal(n)
        if ("missing", name) in refs:
            x[rng.random(n) < 0.2] = np.nan
        columns[name] = x
    original = evaluate(expr, columns, n=n)

    def changed(data):
        return np.max(np.abs(evaluate(expr, data, n=n) - original)) > 1e-6

    active = {k for k, v in columns.items() if changed({**columns, k: np.roll(v, 1)})}
    ops = set()
    for node in nodes:
        op = node["op"]
        family = _FAMILIES.get(op, op)
        if family in ("linear", "tree") and op != "if":
            continue
        if not any(name in active for _, name in iter_refs(node)):
            continue
        # Ablate the subexpression in its full equation. Ignore dead branches,
        # including transformations multiplied by zero on a live column.
        old = node.copy()
        node.clear()
        node.update(op="const", value=0.0)
        if changed(columns):
            ops.add(family)
        node.clear()
        node.update(old)
    return active, ops


def score(spec, limits, kind, width):
    if limits.get("rule") != RULE:
        raise RoundsError("novelty rule differs from frozen unified rule")
    types = {c["name"]: c["type"] for c in spec.get("columns", [])}
    sets, operators = zip(
        *(_probe(spec[k], types) for k in ("treatment", "outcome", "effect"))
    )
    active = set.union(*sets)
    outside = bool(active) and (
        spec.get("link", "logit") not in ("logit", "rd", "identity", "cox")
        or bool(set.union(*operators) - set(limits["families"]))
        or any(types.get(name) == "bimodal" for name in active)
    )
    return Novelty(_complexity(sets, operators), outside)


def thresholds(library, program, label):
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.unified_prior import sample_unified_study

    novelty = program["novelty"]
    seed, n = int(novelty["quantile_seed"]), int(novelty["quantile_samples"])
    percentiles = sorted(
        {float(novelty["dl_quantile"]), *map(float, novelty["dl_buckets"])}
    )
    values = []
    for i in range(n):
        draw = sample_unified_study(
            seed + i, 128, n_ctx=96, library=library, prior=PriorConfig()
        )
        m = draw["meta"]
        keys = ("t", "y", "tau")
        values.append(
            _complexity(
                [set(m["support"][k]) for k in keys], [m["operators"][k] for k in keys]
            )
        )
    result = dict(
        rule=RULE,
        families=sorted(k for k, v in library.raw["operators"].items() if v > 0),
        identity=digest(library),
        grammar=label,
        seed=seed,
        samples=n,
        dl_quantile=float(novelty["dl_quantile"]),
    )
    for name in ("full", "mechanism"):
        result[name] = {
            "n": n,
            "min": min(values),
            "max": max(values),
            "mean": float(np.mean(values)),
            **{f"p{p:g}": float(np.percentile(values, p)) for p in percentiles},
        }
    return result


def _presence(library, settings, mm):
    from oci.longitudinal.multimodal_pfn import _mixed_episode_worker
    from .profile import stream_b_sizes, _stream_b_inputs, _DESIGN_TAG

    designs, bank = _stream_b_inputs(mm.get("paraphrase_bank"))

    outcomes, values, n_extra = Counter(), [], 0
    for step, size in enumerate(stream_b_sizes(mm, settings), 1):
        rng = np.random.default_rng([settings.seed, step, 0x544142])
        include = rng.random() < mm["stream_b_tabular_prob"]
        endpoint = str(
            rng.choice(["binary", "continuous", "rmst"], p=[0.5, 0.25, 0.25])
        )
        design_rng = np.random.default_rng([settings.seed, step, 1, _DESIGN_TAG])
        design = designs[int(design_rng.integers(len(designs)))] if designs else None
        _, rows, prov = _mixed_episode_worker(
            (
                "multimodal_presence",
                design,
                settings.seed,
                step,
                size,
                1,
                bank,
                False,
                (str(library.path), library.sha256),
                1.0,
                include,
                size - mm["query_size"],
                endpoint,
            )
        )
        mechanism = prov["_unified"]
        values.extend(
            v
            for axis in mechanism.meta["permutation_sensitivity"].values()
            for v in axis.values()
        )
        n_extra += int("extra_tabular" in prov)
        outcomes[endpoint] += 1
    return dict(
        episodes=sum(outcomes.values()),
        design_bank=bool(designs),
        paraphrase_bank=bank is not None,
        endpoints=dict(outcomes),
        extra_tabular=n_extra,
        checks=len(values),
        inert=sum(v <= 1e-6 for v in values),
    )


def profile(
    library,
    label,
    settings,
    round_number,
    policy_sha,
    *,
    skip=(),
    rich_cache_dir=None,
    jobs=1,
):
    from oci.tabular_pfn.unified_audit import profile as audit
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.presets import get_preset, preset_sha256
    from dataclasses import asdict

    preset = get_preset("SparseTabularCausalPFN")
    prior = PriorConfig(**{**preset["prior"], "library_path": str(library.path)})
    round_number = library.round
    result = audit(
        prior,
        studies=settings.mixture_draws,
        patients=preset["run"]["min_context_size"],
        queries=preset["run"]["query_size"],
        seed=settings.realized_seed,
        single_draws=settings.effective_draws,
    )
    from . import profile as prof

    mm = prof.multimodal_preset(round_number, explicit="MultimodalTabularPFN")
    if "stream_b" not in skip:
        result["stream_b"] = _presence(library, settings, mm)
    if "stream_c" not in skip:
        cache, source = prof.stream_c_cache_dir(mm, rich_cache_dir)
        result["stream_c"] = prof.profile_stream_c(
            str(library.path),
            library,
            mm,
            settings,
            cache_dir=cache,
            cache_source=source,
            jobs=jobs,
        )
    result.update(
        source_sha256=prof.source_hashes(),
        multimodal_preset=mm["sha256"],
        label=label,
        round=round_number,
        library={"sha256": library.sha256, "path": str(library.path)},
        generator=digest(library),
        settings=asdict(settings),
        preset=preset_sha256(preset),
        policy_sha256=policy_sha,
        status="experimental",
    )
    return result


def check_profile(result, library):
    if not isinstance(result, dict) or result.get("schema") != "unified_profile_v1":
        return ["legacy or invalid unified profile"]
    try:
        return _check_profile(result, library)
    except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc:
        return [f"invalid unified profile ({exc})"]


def _check_profile(result, library):
    from oci.tabular_pfn.presets import get_preset, preset_sha256
    from . import profile as prof

    problems = []
    mm = prof.multimodal_preset(library.round, explicit="MultimodalTabularPFN")
    if (
        result.get("source_sha256") != prof.source_hashes()
        or result.get("multimodal_preset") != mm["sha256"]
    ):
        problems.append("stale profiling code or multimodal preset")
    if result.get("generator") != digest(library) or result.get(
        "preset"
    ) != preset_sha256(get_preset("SparseTabularCausalPFN")):
        problems.append("stale unified profile")
    if (
        result.get("prior_sha256") != library.sha256
        or result.get("round") != library.round
    ):
        problems.append("profile library mismatch")
    if result.get("stream_b", {}).get("inert") != 0:
        problems.append("missing or inactive presence profile")
    rich = result.get("stream_c", {})
    if rich.get("effective", {}).get("inert") != 0 or not rich.get("bound", {}).get(
        "k"
    ):
        problems.append("missing or inactive rich profile")
    else:
        cache = rich.get("cache", {})
        current, _ = prof.stream_c_cache_dir(mm, None)
        if cache.get("source") != "multimodal_preset" or cache.get(
            "manifest_sha256"
        ) != prof.rich_manifest_sha256(current):
            problems.append("different or stale training cache")
    if result.get("permutation", {}).get("inert") != 0:
        problems.append("inactive structural labels")
    if result["rates"]["observed_smaller_arm"]["empty"] >= 0.005 * result["studies"]:
        problems.append("insufficient arm support")
    return problems


def save(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / (result["label"] + ".json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "unified profile",
        out.name,
        result["prior_sha256"],
        "studies",
        result["studies"],
        "empty arms",
        result["rates"]["observed_smaller_arm"]["empty"],
    )
    return out


def compare_profiles(results, directory):
    """Descriptive coverage differences. These are not performance scores."""
    if len(results) < 2:
        return None
    summary = [
        {
            "library": r["prior_sha256"],
            "empty": r["rates"]["observed_smaller_arm"]["empty"],
            "inert": r["permutation"]["inert"],
            "constant": r["rates"]["constant_binary_contexts"],
            "studies": r["studies"],
        }
        for r in results
    ]
    (directory / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def decision(paths, reference):
    """Rank fixed distributions by matched outcome loss under a no-regression constraint."""
    from oci.tabular_pfn import unified_challenge
    from oci.tabular_pfn.unified_prior import generator_hashes

    from oci.tabular_pfn.presets import get_preset

    preset = get_preset("SparseTabularCausalPFN")
    reports, design = [], None
    for path in paths:
        doc = json.loads(Path(path).read_text())
        if (
            doc.get("schema") != "clinical_panel_v1"
            or doc["code_sha256"] != sha256_file(unified_challenge.__file__)
            or doc["runs"]["reference"]["prior"] != reference
            or doc["runs"]["candidate"].get("generator_sha256") != generator_hashes()
        ):
            raise RoundsError(
                "expected a current clinical panel against the preceding fixed prior"
            )
        reference_run, candidate = doc["runs"]["reference"], doc["runs"]["candidate"]
        if (
            type(reference_run.get("training_seed")) is not int
            or not reference_run.get("training_sha256")
            or any(
                reference_run.get(k) != candidate.get(k)
                for k in ("training_seed", "model_sha256", "training_sha256")
            )
            or candidate.get("model_sha256")
            != unified_challenge._fingerprint(preset["model"])
            or candidate["prior"] == reference
            or (
                reference != ROUND_ONE_CONTROL
                and reference_run.get("generator_sha256") != generator_hashes()
            )
        ):
            raise RoundsError("mismatched training seed, budget, generator or model")
        if reference == ROUND_ONE_CONTROL:
            control = get_preset("SparseTabularCausalPFN_round01_control")
            if reference_run.get(
                "measurement_sha256"
            ) != unified_challenge.measurement_hash(control["prior"]):
                raise RoundsError("wrong historical measurement settings")
        current = (
            doc["seed"],
            doc["blocks"],
            doc["context"],
            doc["query"],
            doc["runs"]["reference"]["checkpoint"],
        )
        if design and current != design:
            raise RoundsError("candidate panels or reference checkpoints differ")
        design = current
        if (
            doc["blocks"] < 25
            or doc["context"] < 1000
            or doc["query"] < 128
            or any(
                run.get("teacher")
                or not run.get("all_steps_cuda")
                or run["step"] != preset["run"]["steps"]
                for run in doc["runs"].values()
            )
        ):
            raise RoundsError(
                "comparison requires completed fixed runs and a full matched panel"
            )
        summary = doc["summary"]
        ratios = []
        for endpoint in ("binary", "continuous", "rmst"):
            for width in (8, 32, 512, 2000):
                key = f"{endpoint}/p{width}"
                rows = [
                    r
                    for r in doc["rows"]
                    if r["endpoint"] == endpoint and r["width"] == width
                ]
                pairs = {(r["seed"], r["law"], r["randomized"]) for r in rows}
                expected = {
                    (doc["seed"] + i, law, randomized)
                    for i in range(doc["blocks"])
                    for law in ("zero", "constant", "varying", "reversal")
                    for randomized in (False, True)
                }
                if len(pairs) != len(rows) or pairs != expected:
                    raise RoundsError("incomplete matched panel")
                cell = summary[key]
                for tag in ("reference", "candidate"):
                    for row in rows:
                        data = row[tag]
                        if any(
                            not math.isfinite(data[k]) or data[k] < 0
                            for k in ("cate_mse", "arm_mse")
                        ):
                            raise RoundsError("invalid study loss")
                        if (
                            row["law"] == "zero"
                            or (row["law"] == "constant" and endpoint == "continuous")
                        ) and data["null_sd"] is None:
                            raise RoundsError("missing null prediction spread")
                        if (
                            data["null_sd"] is not None
                            and not 0 <= data["null_sd"] < math.inf
                        ):
                            raise RoundsError("invalid null prediction spread")
                    for metric, value in unified_challenge._summary(rows, tag).items():
                        stated = cell[tag][metric]
                        if value is None and stated is None:
                            continue
                        if (
                            value is None
                            or stated is None
                            or not math.isfinite(value)
                            or not math.isclose(
                                value, stated, rel_tol=1e-9, abs_tol=1e-12
                            )
                        ):
                            raise RoundsError("inconsistent panel summary")
                for metric, value in unified_challenge._paired(
                    rows, doc["seed"]
                ).items():
                    if not np.allclose(value, cell[metric], rtol=1e-9, atol=1e-12):
                        raise RoundsError("inconsistent panel interval")
                ratios.append(
                    summary[key]["candidate"]["cate_rmse"]
                    / max(1e-12, summary[key]["reference"]["cate_rmse"])
                )
        eligible = (
            doc["promotion"]["eligible"]
            and unified_challenge.promotion_checks(summary, full_scale=True)["eligible"]
        )
        reports.append(
            dict(
                path=str(Path(path).resolve()),
                sha256=sha256_file(path),
                eligible=eligible,
                prior=doc["runs"]["candidate"]["prior"],
                score=float(np.mean(ratios)),
            )
        )
    valid = [r for r in reports if r["eligible"]]
    winner = (
        min(valid, key=lambda r: (r["score"], r["prior"]))["prior"] if valid else None
    )
    return dict(
        schema="unified_matched_decision_v1",
        reference=reference,
        winner=winner,
        reports=reports,
    )


def optimize(folder, paths, reference, *, verify=False, fresh=False):
    dst = folder / "unified_decision.json"
    if verify:
        if not dst.exists():
            raise RoundsError("no unified decision")
        try:
            saved = json.loads(dst.read_text())
            paths = [row["path"] for row in saved["reports"]]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise RoundsError(f"invalid unified decision: {exc}") from exc
    if not paths:
        raise RoundsError(
            "unified optimization requires --matched-report from unified_challenge --clinical"
        )
    try:
        result = decision(paths, reference)
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        raise RoundsError(f"invalid matched report: {exc}") from exc
    if verify:
        if result != saved:
            raise RoundsError("unified decision changed")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not fresh:
            raise RoundsError("unified decision exists, use --verify or --fresh")
        dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("unified decision", result["winner"] or "no candidate passed")
    return result
