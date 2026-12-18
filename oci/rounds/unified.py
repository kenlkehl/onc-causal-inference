"""Public profile and empirical novelty score for unified, fixed-distribution rounds.

The score is surprisal of the structural support sizes, not grammar DL. No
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

RULE = "unified_support_surprisal_v1"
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


def _bucket(n):
    # Exact 0,1 and log-spaced counts thereafter.
    return int(n).bit_length()


def _signature(sets, width=None):
    sig = [_bucket(len(c)) for c in sets]
    sig.extend(
        [_bucket(len(set.union(*sets))), _bucket(len(sets[0] & (sets[1] | sets[2])))]
    )
    if width is not None:
        sig.append(_bucket(width))
    return sig


@dataclass(frozen=True)
class Novelty:
    bits: float
    out_of_support: bool = False


def _bits(signature, counts, n):
    # Product of smoothed marginals. Keep unseen combinations finite so
    # a single rare bin cannot trigger automatic out-of-support acceptance.
    return -sum(
        math.log2((axis.get(str(v), 0) + 0.5) / (n + 16.5))
        for v, axis in zip(signature, counts, strict=True)
    )


def score(spec, limits, kind, width):
    if limits.get("rule") != RULE:
        raise RoundsError("novelty rule differs from frozen unified rule")
    from causal_programs.expr import iter_refs

    sets = [
        {name for _, name in iter_refs(spec[k])}
        for k in ("treatment", "outcome", "effect")
    ]
    full = kind == "tabular"
    signature = _signature(sets, width if full else None)
    measure = "full" if full else "mechanism"
    return Novelty(_bits(signature, limits[measure]["counts"], limits["samples"]))


def thresholds(library, program, label):
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.unified_prior import sample_unified_study

    novelty = program["novelty"]
    seed, n = int(novelty["quantile_seed"]), int(novelty["quantile_samples"])
    percentiles = sorted(
        {float(novelty["dl_quantile"]), *map(float, novelty["dl_buckets"])}
    )
    signatures = []
    for i in range(n):
        draw = sample_unified_study(
            seed + i, 128, n_ctx=96, library=library, prior=PriorConfig()
        )
        m = draw["meta"]
        signatures.append(
            _signature([set(m["support"][k]) for k in ("t", "y", "tau")], m["p"])
        )
    result = dict(
        rule=RULE,
        identity=digest(library),
        grammar=label,
        seed=seed,
        samples=n,
        dl_quantile=float(novelty["dl_quantile"]),
    )
    for name, length in (("full", 6), ("mechanism", 5)):
        cols = list(zip(*signatures))[:length]
        counts = [dict(Counter(map(str, c))) for c in cols]
        values = [_bits(row[:length], counts, n) for row in signatures]
        result[name] = {
            "counts": counts,
            "n": n,
            "min": min(values),
            "max": max(values),
            "mean": float(np.mean(values)),
            **{f"p{p:g}": float(np.percentile(values, p)) for p in percentiles},
        }
    return result


def _presence(library, settings, mm):
    from oci.longitudinal.multimodal_pfn import _mixed_episode_worker
    from .profile import stream_b_sizes

    outcomes, values, n_extra = Counter(), [], 0
    for step, size in enumerate(stream_b_sizes(mm, settings), 1):
        rng = np.random.default_rng([settings.seed, step, 0x544142])
        include = rng.random() < mm["stream_b_tabular_prob"]
        endpoint = str(
            rng.choice(["binary", "continuous", "rmst"], p=[0.5, 0.25, 0.25])
        )
        _, rows, prov = _mixed_episode_worker(
            (
                "multimodal_presence",
                None,
                settings.seed,
                step,
                size,
                1,
                None,
                False,
                (str(library.path), library.sha256),
                1.0,
                include,
                0.0,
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
                or run["step"] != 45000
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
                for tag in ("reference", "candidate"):
                    value = math.sqrt(
                        float(np.mean([r[tag]["cate_mse"] for r in rows]))
                    )
                    if (
                        not math.isfinite(value)
                        or value != summary[key][tag]["cate_rmse"]
                    ):
                        raise RoundsError("inconsistent panel summary")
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
        saved = json.loads(dst.read_text())
        paths = [row["path"] for row in saved["reports"]]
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
