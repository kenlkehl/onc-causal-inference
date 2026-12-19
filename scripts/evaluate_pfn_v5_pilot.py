"""Unsealed paired stress and transfer panels for pfn_v5_pilot.py."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.unified_challenge import clinical_studies
from scripts.pfn_mechanism_diagnostics import exact_study
from scripts.pfn_v5_pilot import PilotPFN, disable_cudnn_attention, make_episode


def controls(seed, n=2048, width=500):
    """Balanced queries. Reuse all random variables for every treatment law."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, (n + 128, width), dtype=np.int8)
    x[n:, :3] = np.indices((2, 2, 2)).reshape(3, -1).T.repeat(16, axis=0)
    a, b, c = (2 * x[:, :3].astype(float) - 1).T
    x = x[:, rng.permutation(width)]
    u, v, w = rng.random((3, n))
    normal = rng.normal(size=n)
    for law, modifier, obs in [
        ("pair", b * c, 0),
        ("main", b, 0),
        ("null", 0 * b, 0),
        ("weak", 0.3 * b * c, 0),
        ("pair", b * c, 1),
        ("null", 0 * b, 1),
    ]:
        t = u < (0.5 + 0.3 * obs * a[:n])
        z = modifier * (-1.0) ** seed
        for ot in ("binary", "continuous", "rmst"):
            event = None
            if ot == "binary":
                base = 0.38 + 0.13 * a
                effect = 0.12 * z
                y = v < base[:n] + t * effect[:n]
            elif ot == "continuous":
                base = 0.6 * a
                effect = 0.6 * z
                y = base[:n] + t * effect[:n] + normal
            else:
                rate = np.exp(0.6 * a)
                treated = rate * np.exp(-0.55 * z)
                base = -np.expm1(-rate) / rate
                effect = -np.expm1(-treated) / treated - base
                event_time = -np.log(v) / np.where(t, treated[:n], rate[:n])
                # Censoring depends on arm and is conditionally independent.
                censor = np.minimum(1.0, -np.log(w) / np.where(t, 0.30, 1.50))
                event = event_time <= censor
                y = np.minimum(event_time, censor)
            yield (
                {"panel": "control", "seed": seed, "ot": ot, "law": law, "obs": obs},
                (x, t, y, event, base[n:], effect[n:], 1.0),
            )


def panels(prior, blocks):
    for n in [1280, 2560, 7680]:
        for effect in ["0", "0.125", "-0.125", "varying"]:
            for direction in [-1, 1, 0]:
                x, t, y, q = exact_study(n, direction, effect)
                d = (
                    0.125 * (2 * q[:, 1] - 1)
                    if effect == "varying"
                    else np.full(len(q), float(effect))
                )
                yield (
                    {
                        "panel": "exact",
                        "seed": n,
                        "ot": "binary",
                        "law": effect,
                        "obs": direction,
                    },
                    (np.vstack([x, q]), t, y, None, 0.25 + 0.25 * q[:, 0], d, 1.0),
                )
    for j in range(blocks):
        yield from controls(711056 + j)
        n = 1280
        seed = 891646 + j
        for obs in [0, 1]:
            for s in clinical_studies(
                seed,
                n,
                128,
                randomized=not obs,
                sign=(-1) ** j,
                widths=(32 if j % 4 in (0, 3) else 500,),
            ):
                yield (
                    {
                        "panel": "clinical",
                        "seed": seed,
                        "ot": s["endpoint"],
                        "law": s["law"],
                        "obs": obs,
                        "form": s["modifier_form"],
                        "link": s["binary_link"],
                    },
                    (
                        s["X"],
                        s["t"][:n],
                        s["y"][:n],
                        s["event"][:n] if s["event"] is not None else None,
                        s["true_y0"][n:],
                        s["true_ite"][n:],
                        1.0,
                    ),
                )
        for k in range(10):
            seed = 27561250 + 10 * j + k
            ep = make_episode(prior, seed, n)
            meta = ep["meta"]
            yield (
                {
                    "panel": "v5",
                    "seed": seed,
                    "ot": meta["outcome_type"],
                    "law": meta["effect_structure"],
                    "obs": int(not meta["randomized"]),
                    "hidden": meta["unmeasured"],
                },
                (
                    ep["X"],
                    ep["t"][:n],
                    ep["y"][:n],
                    ep["event"][:n] if meta["outcome_type"] == "rmst" else None,
                    ep["true_y0"][n:],
                    ep["true_ite"][n:],
                    meta.get("noise_unit", 1.0),
                ),
            )


@torch.inference_mode()
def evaluate(m, meta, x, t, y, event, base, effect, unit):
    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device=m.centers.device, dtype=torch.float32
        )

    n = len(t)
    X = tensor(x)
    mask = X.isnan().float()
    logits, _, scale, mem = m(
        X[:n],
        tensor(t),
        tensor(y),
        X[n:],
        M_ctx=mask[:n],
        M_q=mask[n:],
        outcome_type=meta["ot"],
        event_ctx=None if event is None else tensor(event),
    )
    arms = m.risk_stats(logits, scale)[0].cpu().double().numpy() / unit
    pred = arms[:, 1] - arms[:, 0]
    truth = effect.astype(float) / unit
    err = pred - truth
    oracle = base.astype(float)[:, None] / unit + np.column_stack(
        [np.zeros_like(truth), truth]
    )
    row = dict(
        meta,
        n=n,
        p=x.shape[1],
        mse=np.mean(err**2),
        cmse=err.var(),
        arm=np.mean((arms - oracle) ** 2),
        pate=pred.mean(),
        ate=truth.mean(),
        pvar=pred.var(),
        var=truth.var(),
        cov=np.mean((pred - pred.mean()) * (truth - truth.mean())),
    )
    if meta["panel"] == "exact":
        raw = m._query_solver_stats(X[n:], mask[n:], mem)
        row["solver"] = float((raw[6] - raw[5]).mean())
    return row


def run(args):
    disable_cudnn_attention()
    torch.set_num_threads(1)
    for variant in args.variants:
        start = time.monotonic()
        src = args.checkpoint if variant == "start" else args.out / variant / "pilot.pt"
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        m = PilotPFN.from_checkpoint(ckpt, args.device).eval()
        if variant != "start":
            assert ckpt["pilot_spec"]["variant"] == variant
            m.variant = variant
        prior = dict(
            ckpt["prior"],
            library_path="benchmarks/prior_rounds/library/unified_v5.json",
            role_hint_prob=0.0,
        )
        del ckpt
        path = args.out / (variant + ".jsonl")
        with path.open("x") as f:
            for i, (meta, data) in enumerate(panels(prior, args.blocks), 1):
                row = evaluate(m, meta, *data)
                f.write(
                    json.dumps(row, default=lambda x: x.item(), allow_nan=False) + "\n"
                )
                if i % 20 == 0:
                    f.flush()
                    print(variant, i, round(time.monotonic() - start, 2), flush=True)
        print(variant, "done", i, round(time.monotonic() - start, 2), flush=True)
        del m


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("variants", nargs="+")
    cli.add_argument("--blocks", type=int, default=12)
    cli.add_argument("--device", default="cuda")
    run(cli.parse_args())
