"""Paired controls for confounding and pair suppression on a frozen tabular PFN.

Run from the repo root with PYTHONPATH=. No optimizer or weight updates.
The optional grid intervention is an inference diagnostic only.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.training import load_tabular_run


def exact_study(n, direction, effect):
    """Eight equal strata. Every arm event rate is exact in every stratum."""
    cells = np.indices((2, 2, 2)).reshape(3, -1).T
    if n % 640:
        raise ValueError("n must be divisible by 640")
    t, y = [], []
    for a, b, _ in cells:
        for arm in (0, 1):
            k = round(n / 8 * (0.5 + 0.3 * direction * (2 * a - 1) * (2 * arm - 1)))
            delta = (2 * b - 1) * 0.125 if effect == "varying" else float(effect)
            rate = 0.25 + 0.25 * a + delta * arm
            events = round(k * rate)
            if not np.isclose(events / k, rate):
                raise ValueError("arm size does not support the exact rate")
            t.extend([arm] * k)
            y.extend([1] * events + [0] * (k - events))
    order = np.random.default_rng(18700 + n).permutation(n)
    return (
        cells.repeat(n // 8, axis=0)[order],
        np.array(t)[order],
        np.array(y)[order],
        cells,
    )


def arm_probe(m, x, t, y, q):
    """Keep patient features and fitted regression fixed, move the output grid only."""
    mem, scale = m.condition(x, t, y)
    qmask = torch.zeros_like(q)
    raw = m._query_solver_stats(q, qmask, mem)
    base = torch.stack(raw[5:7], dim=-1)
    arm_feats = torch.stack(
        [
            raw[5],
            raw[6],
            raw[7],
            raw[9],
            raw[10],
            raw[11].sqrt(),
            raw[12].sqrt(),
            torch.full_like(raw[5], float(np.log1p(len(t)))),
        ],
        dim=-1,
    )
    cal = m.arm_cal(arm_feats)
    width = torch.nn.functional.softplus(cal[:, 2:] + 0.5) + 0.15

    def hist(s, shift):
        center = (s.logit_offsets(base) + shift).clamp(m.centers[0], m.centers[-1])
        return (
            -0.5
            * (
                (m.centers[None, None, :] - center[..., None]) / width[..., None]
            ).square()
        )

    logits = m.query(q, mem, scale)[0]
    solver = hist(scale, cal[:, :2])
    residual = logits - solver

    def contrast(values):
        return values[:, 1] - values[:, 0]

    def effects(values):
        d = contrast(values)
        return [float(d.mean()), float(d[q[:, 1] == 1].mean() - d[q[:, 1] == 0].mean())]

    out = {
        "raw": effects(base),
        "density_weighted": effects(
            m.risk_stats(hist(scale, 0.0) + m.bin_widths.log(), scale)[0]
        ),
        "weighted_final": effects(m.risk_stats(logits + m.bin_widths.log(), scale)[0]),
        "cruderd": float(scale.rate[1] - scale.rate[0]),
    }
    for key, rate in [
        ("arm", scale.rate),
        ("pooled", scale.rate.mean().expand(2)),
        ("flipped", scale.rate.flip(0)),
    ]:
        s = replace(scale, rate=rate)
        for part, log in [
            ("width", hist(s, 0.0)),
            ("cal", hist(s, cal[:, :2])),
            ("final", hist(s, cal[:, :2]) + residual),
        ]:
            out[key + "_" + part] = effects(m.risk_stats(log, s)[0])
    return out


def pair_probe(m, seed, p, law, steepness):
    """Compare logits under matched score and embedding substitutions."""
    n = 2048
    rng = np.random.default_rng(48323 + seed)
    x = rng.integers(0, 2, (n + 128, p), dtype=np.int8)
    x[-128:, :3] = np.indices((2, 2, 2)).reshape(3, -1).T.repeat(16, axis=0)
    a, b, c = (2 * x[:, :3] - 1).T
    t = rng.integers(0, 2, n)
    modifier = {"pair": b * c, "main": b, "null": 0 * b}[law]
    d = 0.12 * (-1) ** seed * modifier
    y = rng.random(n) < (0.38 + 0.13 * a[:n] + t * d[:n])
    x, t, y = [
        torch.as_tensor(z, dtype=torch.float32, device=m.centers.device)
        for z in (x, t, y)
    ]
    layer = m.cate_pair_gate_head
    recorded = []
    hook = layer.register_forward_hook(
        lambda _, inputs, output: recorded.append(inputs[0])
    )
    try:
        logits, _, scale, mem = m(x[:n], t, y, x[n:])
    finally:
        hook.remove()
    idx = (mem.cate_pair_a + mem.cate_pair_b == 3) & (
        mem.cate_pair_a * mem.cate_pair_b == 2
    )
    # Pair B,C has global indices 1,2.
    u = recorded[0]
    stats = u[:, -4:]
    tau = m.risk_stats(logits, scale)[0].diff(dim=1).flatten().cpu().numpy()
    truth = d[n:].astype(float)
    result = {
        "seed": seed,
        "steepness": steepness,
        "p": p,
        "law": law,
        "selected": bool(idx.any()),
        "mse": float(np.mean((truth - tau) ** 2)),
        "amplitude": float(tau @ truth / (truth @ truth)) if np.any(truth) else None,
        "frac_at_floor": float((layer(u).sigmoid() <= 0.001).float().mean()),
    }
    # Exploratory ablation only. Compare the learned gate to a smooth
    # threshold applied to the same residual statistic for every pair.
    # Account for how many candidate pairs were screened. This is a
    # heuristic, not a hypothesis test or a change to the checkpoint.
    cutoff = np.sqrt(2 * np.log(p * (p - 1) / 0.05))

    def evidence(_, inputs, output):
        score = inputs[0][:, -4:-3].abs() * 5
        return torch.maximum(output, steepness * (score - float(cutoff)))

    hook = layer.register_forward_hook(evidence)
    try:
        alternate, _, sc, _ = m(x[:n], t, y, x[n:])
    finally:
        hook.remove()
    candidate = m.risk_stats(alternate, sc)[0].diff(dim=1).flatten().cpu().numpy()
    result.update(
        alt_mse=float(np.mean((truth - candidate) ** 2)),
        alt_amplitude=float(candidate @ truth / (truth @ truth))
        if np.any(truth)
        else None,
    )
    if not idx.any():
        return result
    target = u[idx]
    values = target.repeat(6, 1)
    # Actual input, no interaction score, two strong scores, and a swap of
    # the column embeddings with an unrelated pair in the same study.
    values[1, -4:-1] = 0
    z = values.new_tensor([15.0, -15.0])
    values[2:4, -4:-1] = torch.stack([z / 5, z.abs() / 5, z.abs().log1p()], dim=-1)
    other = u[~idx][stats[~idx, 0].abs().argmin()]
    values[4, :-4] = other[:-4]
    values[5] = other
    zlog = layer(values).flatten()
    gate = zlog.sigmoid().clamp_min(0.001)
    # Effective minimum ridge penalty on an unscaled product is
    # min_penalty / gate**2.
    result.update(
        z=float(target[0, -4] * 5),
        logit=float(zlog[0]),
        gate=float(gate[0]),
        no_z=float(gate[1]),
        positive15=float(gate[2]),
        negative15=float(gate[3]),
        other_embeddings=float(gate[4]),
        other=float(gate[5]),
        slope_at_logit=float((zlog[2] - zlog[1]) / 15.0),
        min_penalty=float(m.log_lam_tau.exp().clamp_min(0.05).min()),
    )
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("probe", choices=["arms", "pairs"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--steepness", type=float, default=2.0)
    args = parser.parse_args()
    m, ckpt = load_tabular_run(args.run, args.device)

    def emit(row):
        print(json.dumps(dict(step=ckpt["step"], **row), allow_nan=False), flush=True)

    if args.probe == "arms":
        for n in [1280, 2560, 7680]:
            for effect in ["0", "0.125", "-0.125", "varying"]:
                for direction in [1, -1, 0]:
                    batch = exact_study(n, direction, effect)
                    ts = [
                        torch.as_tensor(v, device=args.device, dtype=torch.float32)
                        for v in batch
                    ]
                    emit(
                        dict(
                            n=n, direction=direction, effect=effect, **arm_probe(m, *ts)
                        )
                    )
    else:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            for p in [3, 500]:
                for law in ["pair", "main", "null"]:
                    emit(pair_probe(m, seed, p, law, args.steepness))


if __name__ == "__main__":
    main()
