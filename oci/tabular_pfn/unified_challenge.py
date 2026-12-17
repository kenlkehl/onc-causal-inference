"""Independent, unsealed paired challenges for candidate tabular checkpoints.

The challenge does not import any training simulator or open any cohort. Each
repetition is one cluster across duplicated patients, endpoints and widths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq


def matched_studies(seed, context, query, *, widths=(1, 32), randomized=False, sign=1):
    """Hold patients, assignment, baseline, average effect and random errors fixed.

    Stratify both the context and queries to have equal masses in the two groups.
    Positive binary effects increase event probability. RMST is in horizon units.
    """
    if (
        sign not in (-1, 1)
        or min(context, query) < 2
        or context % 2
        or query % 2
        or not widths
        or min(widths) < 1
    ):
        raise ValueError(
            "expected even positive sample sizes, positive widths and a sign of +/-1"
        )
    rng = np.random.default_rng(seed)
    n = context + query
    x = np.concatenate(
        [rng.permutation(np.arange(size) % 2) for size in (context, query)]
    )
    p0 = np.array([0.2, 0.6])
    prop = np.full(n, 0.5) if randomized else 0.2 + 0.6 * x
    t = (rng.random(n) < prop).astype(np.float32)
    u, z = rng.random(n), rng.normal(size=n)
    # RMST challenge uses an early-event mixture with a long survivor tail.
    # E[min(T,1)] = .03 * (1-p) + p. Censoring differs by arm.
    early = rng.uniform(0.005, 0.055, n)
    censor = rng.exponential(np.where(t > 0, 0.75, 1.75))
    mean = sign * 0.1
    odds = p0 / (1.0 - p0)
    ratio = brentq(
        lambda r: np.mean(odds * r / (1.0 + odds * r)) - p0.mean() - mean, 0.001, 100.0
    )
    effects = {
        "zero": np.zeros(2),
        "constant": np.full(2, mean),
        "low_more": sign * np.array([0.15, 0.05]),
        "high_only": sign * np.array([0.0, 0.20]),
        "reversal": sign * np.array([-0.05, 0.25]),
    }
    for width in widths:
        extra = np.random.default_rng([seed, 17]).normal(size=(width - 1, n)).T
        table = np.column_stack([x, extra]).astype(np.float32)
        for endpoint in ("binary", "continuous", "rmst"):
            contrasts = dict(effects)
            if endpoint == "binary":
                contrasts["rr"] = p0 * mean / p0.mean()
                contrasts["odds"] = odds * ratio / (1.0 + odds * ratio) - p0
            for label, tau in contrasts.items():
                control, diff = p0[x], tau[x]
                factual = control + t * diff
                event = None
                if endpoint == "binary":
                    y = u < factual
                elif endpoint == "continuous":
                    y = factual + 0.25 * z
                else:
                    death = np.where(u < (factual - 0.03) / 0.97, 2.0, early)
                    event = ((death <= 1) & (death <= censor)).astype(np.float32)
                    y = np.minimum(np.minimum(death, censor), 1.0)
                yield {
                    "X": table,
                    "t": t,
                    "y": y.astype(np.float32),
                    "event": event,
                    "true_y0": control,
                    "true_ite": diff,
                    "endpoint": endpoint,
                    "law": label,
                    "width": width,
                    "group": x,
                    "randomized": randomized,
                    "seed": seed,
                }


@torch.inference_mode()
def _score(model, study, n, device):
    def tensor(a):
        return torch.as_tensor(a, device=device)

    x = tensor(study["X"])
    evt = study["event"]
    logits, _, scale, _ = model(
        x[:n],
        tensor(study["t"][:n]),
        tensor(study["y"][:n]),
        x[n:],
        M_ctx=torch.zeros_like(x[:n]),
        M_q=torch.zeros_like(x[n:]),
        outcome_type=study["endpoint"],
        event_ctx=None if evt is None else tensor(evt[:n]),
    )
    mu = model.risk_stats(logits, scale)[0].cpu().double().numpy()
    truth = study["true_ite"][n:]
    pred = mu[:, 1] - mu[:, 0]
    group = study["group"][n:]
    gap = pred[group == 1].mean() - pred[group == 0].mean()
    target = truth[group == 1].mean() - truth[group == 0].mean()
    return {
        "cate_mse": float(np.mean((pred - truth) ** 2)),
        "constant_mse": float(np.mean((pred.mean() - truth) ** 2)),
        "zero_mse": float(np.mean(truth**2)),
        "arm_mse": float(
            np.mean(
                (
                    mu
                    - study["true_y0"][n:, None]
                    - np.column_stack([np.zeros_like(truth), truth])
                )
                ** 2
            )
        ),
        "predicted_gap": float(gap),
        "true_gap": float(target),
        "rank_correct": float(gap * target > 0) if abs(target) > 1e-6 else None,
        "null_sd": float(pred.std()) if abs(target) <= 1e-6 else None,
    }


def _summary(rows, method):
    metrics = [row[method] for row in rows]

    def mean(key):
        values = [m[key] for m in metrics if m[key] is not None]
        return float(np.mean(values)) if values else None

    gap = np.array([m["predicted_gap"] for m in metrics])
    truth = np.array([m["true_gap"] for m in metrics])
    return {
        **{
            k.removesuffix("_mse") + "_rmse": float(np.sqrt(mean(k)))
            for k in ("cate_mse", "constant_mse", "zero_mse", "arm_mse")
        },
        "rank_correct": mean("rank_correct"),
        "false_heterogeneity_sd": mean("null_sd"),
        "gap_calibration_slope": float(gap @ truth / (gap @ gap))
        if gap @ gap > 1e-12
        else None,
        "gap_rmse": float(np.mean((gap - truth) ** 2) ** 0.5),
    }


def _paired(rows, seed):
    # Bootstrap complete seed blocks. Never count the replicated patients as independent.
    clusters = {}
    for row in rows:
        clusters.setdefault(row["seed"], []).append(
            [row[m]["cate_mse"] for m in ("reference", "candidate")]
        )
    pairs = np.array([np.mean(block, axis=0) for block in clusters.values()])
    delta = float(np.diff(np.sqrt(pairs.mean(0)))[0])
    bounds = None
    if len(pairs) >= 10:
        sample = np.random.default_rng(seed).integers(
            len(pairs), size=(2000, len(pairs))
        )
        boot = np.diff(np.sqrt(pairs[sample].mean(1)), axis=1)
        bounds = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "seed_blocks": len(clusters),
        "candidate_minus_reference_rmse": delta,
        "paired_interval": bounds,
    }


def compare(reference, candidate, *, seed, blocks, context, query, device):
    from .training import file_sha256, load_tabular_run

    if blocks < 1:
        raise ValueError("need positive number of blocks")
    models, identities = {}, {}
    for tag, path in (("reference", reference), ("candidate", candidate)):
        model, saved = load_tabular_run(path, device)
        models[tag] = model
        identities[tag] = {
            "checkpoint": file_sha256(Path(path) / "checkpoint.pt"),
            "step": saved["step"],
            "prior": saved.get("prior_library_sha256"),
        }
        settings = saved["settings"]
        if teacher := settings.get("teacher"):
            from .teaching import policy_payload

            identities[tag]["teacher"] = {
                "config": teacher["config"],
                "code_sha256": teacher["code_sha256"],
                "rounds": teacher["rounds"],
                "last_used": policy_payload(teacher["last_used"]).sha256,
            }
        identities[tag]["generator_sha256"] = settings.get("unified_generator_sha256")
        identities[tag]["training_seed"] = settings.get("seed")
        budget = (
            saved["step"],
            saved["model"],
            *[
                settings.get(k)
                for k in (
                    "grad_accum_steps",
                    "steps",
                    "seed",
                    "min_context_size",
                    "context_size",
                    "query_size",
                    "lr",
                    "weight_decay",
                    "warmup_steps",
                    "init_from_sha256",
                )
            ],
        )
        if tag == "reference":
            benchmark = budget
        elif budget != benchmark:
            raise ValueError(
                "match the training budget, initialization, seed and architecture"
            )
        del saved
    rows = []
    for i in range(blocks):
        for randomized in (False, True):
            for study in matched_studies(
                seed + i,
                context,
                query,
                randomized=randomized,
                sign=1 if i % 2 == 0 else -1,
            ):
                rows.append(
                    {
                        **{
                            k: study[k]
                            for k in ("seed", "endpoint", "law", "width", "randomized")
                        },
                        **{
                            tag: _score(model, study, context, device)
                            for tag, model in models.items()
                        },
                    }
                )
    summary = {}
    for endpoint in ("binary", "continuous", "rmst"):
        selection = [r for r in rows if r["endpoint"] == endpoint]
        for label, group in [
            ("all", selection),
            ("one_column", [r for r in selection if r["width"] == 1]),
            ("padded", [r for r in selection if r["width"] > 1]),
        ]:
            summary[endpoint + "/" + label] = {
                **{tag: _summary(group, tag) for tag in models},
                **_paired(group, seed),
            }
    return {
        "schema": "unified_challenge_v1",
        "runs": identities,
        "seed": seed,
        "blocks": blocks,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "context": context,
        "query": query,
        "summary": summary,
        "rows": rows,
    }


def train_pilot(root, seed, reference_prior, candidate_prior, *, adaptive=False):
    """A CPU wiring check for fixed prior comparisons or online teaching."""
    from dataclasses import asdict, replace

    from causal_programs.unified import UnifiedPrior

    from .model import TabularModelConfig
    from .presets import ROUND01_LIBRARY, get_preset
    from .prior import PriorConfig
    from .program_prior import load_library
    from .teaching import DEFAULT_CONFIG, TeachingConfig
    from .training import run_tabular_training

    preset = get_preset("SparseTabularCausalPFN_unified")
    config = TabularModelConfig(
        **{
            **preset["model"],
            "col_dim": 32,
            "study_width": 32,
            "heads": 4,
            "study_layers": 1,
            "col_attn_layers": 1,
            "bins": 17,
            "top_k_nuis": 12,
            "top_k_cate": 10,
            "attn_slots": 8,
            "pair_top_k": 6,
            "epi_pair_k": 6,
        }
    )
    candidate = candidate_prior or preset["prior"]["library_path"]
    distributions = {
        "reference": reference_prior or (candidate if adaptive else ROUND01_LIBRARY),
        "candidate": candidate,
    }
    for path in distributions.values():
        load_library(path)
    root.mkdir(parents=True, exist_ok=False)
    runs = {}
    for tag, path in distributions.items():
        runs[tag] = root / tag
        recipe = preset["prior"]
        if not isinstance(load_library(path), UnifiedPrior):
            # Preserve the exact historical family weights and measurement settings.
            replay = get_preset("SparseTabularCausalPFN_programs_round01")["prior"]
            recipe = {
                **replay,
                **{
                    key: recipe[key]
                    for key in (
                        "continuous_outcome_prob",
                        "survival_outcome_prob",
                        "survival_estimand",
                        "role_hint_prob",
                    )
                },
            }
        prior = PriorConfig(**{**recipe, "library_path": str(path)})
        options = {
            "run_dir": runs[tag],
            "steps": 100,
            "device": "cpu",
            "cfg": config,
            "prior": prior,
            "min_context_size": 80,
            "context_size": 200,
            "query_size": 32,
            "grad_accum_steps": 3,
            "eval_every": 0,
            "warmup_steps": 10,
            "save_every": 100,
            "seed": seed,
        }
        if adaptive and tag == "candidate":
            options["outer_loop"] = asdict(
                replace(
                    TeachingConfig.load(DEFAULT_CONFIG),
                    round_steps=25,
                    probe_every=1,
                    min_visits=3,
                    context=96,
                    queries=32,
                    max_width=64,
                )
            )
        run_tabular_training(**options, stop_at_step=50)
        options.pop("outer_loop", None)
        run_tabular_training(**options, resume=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--pilot-dir",
        type=Path,
        help="Train two tiny CPU models in a new directory first",
    )
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument(
        "--adaptive-pilot",
        action="store_true",
        help="Compare fixed and adaptive sampling of the same unified prior on CPU.",
    )
    parser.add_argument("--reference-prior", type=Path)
    parser.add_argument("--candidate-prior", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=800)
    parser.add_argument("--query", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=21079291)
    parser.add_argument("--device", default="cpu")
    options = vars(parser.parse_args())
    path = options.pop("out")
    if path.exists():
        parser.error("choose a fresh output file")
    pilot = options.pop("pilot_dir")
    adaptive = options.pop("adaptive_pilot")
    seed = options.pop("training_seed")
    ref, cand = options.pop("reference_prior"), options.pop("candidate_prior")
    if adaptive and (pilot is None or ref):
        parser.error(
            "--adaptive-pilot requires --pilot-dir and shares --candidate-prior across both runs"
        )
    if pilot is not None:
        if options["candidate"] or options["reference"]:
            parser.error("supply either --pilot-dir or existing model directories")
        options.update(train_pilot(pilot, seed, ref, cand, adaptive=adaptive))
    elif ref or cand or not options["candidate"] or not options["reference"]:
        parser.error(
            "provide --candidate and --reference, or --pilot-dir with optional prior paths"
        )
    result = compare(**options)
    encoded = json.dumps(result, allow_nan=False, indent=2)
    with path.open("x") as fp:
        fp.write(encoded + "\n")
    print(
        json.dumps(
            {k: v for k, v in result["summary"].items() if k.endswith("/all")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
