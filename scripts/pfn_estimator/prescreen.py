"""Exploratory all-variable pair searches ahead of the nuisance fit.

Runs on copies of synthetic inputs, with no updates to the model. See README.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.outcomes import rmst_working_time
from scripts.evaluate_pfn_v5_pilot import evaluate
from scripts.pfn_v5_pilot import disable_cudnn_attention

from .analyze import SCALE, read, write
from .assignment import discover, structural_key
from .evaluate import fingerprint
from .panels import new_panels
from .run import SEEDS, digest_file, model_for


def thresholds(x):
    """Closest nontrivial split, retaining equal values in the same group."""
    cuts = np.full(x.shape[1], np.nan)
    for i, col in enumerate(x.T):
        z = np.sort(col[np.isfinite(col)].astype(float))
        possible = np.flatnonzero(z[1:] > z[:-1])
        if len(possible):
            k = possible[np.argmin(np.abs((possible + 1) * 2 - len(z)))]
            cuts[i] = (z[k] + z[k + 1]) / 2
    return cuts


def arm_contrasts(bits, response, i, j):
    """Four-cell interaction contrasts and their variances on the response scale."""
    masks = [np.ascontiguousarray(bits == code, dtype=float) for code in (0, 1)]
    y = np.asarray(response, dtype=float)
    contrast = np.zeros(len(i))
    var = np.zeros(len(i))
    inv = np.zeros(len(i))
    ok = np.ones(len(i), dtype=bool)
    if len(y) < 64:
        return contrast, var, ~ok
    for m, z in enumerate(masks):
        for k, h in enumerate(masks):
            if k < m:
                continue
            n = z.T @ h
            u = z.T @ (h * y[:, None])
            q = z.T @ (h * y[:, None] ** 2)
            for left, right in [(i, j)] if k == m else [(i, j), (j, i)]:
                nobs = n[left, right]
                ok &= nobs >= 16
                d = nobs.clip(min=2)
                mean = u[left, right] / d
                contrast += (1 if m == k else -1) * mean
                var += np.maximum(q[left, right] - mean**2 * d, 0) / (d - 1) / d
                inv += 1 / d
    return contrast / 4, np.maximum(var, inv * y.var(ddof=1)) / 16, ok


def outcome_scan(bits, t, y, event):
    y = y.astype(float)
    if event is not None:
        y = rmst_working_time(
            *map(torch.as_tensor, (t, y, event)), pooled=False
        ).numpy()
    else:
        y = y.clip(y.mean() - 5 * y.std(), y.mean() + 5 * y.std())
    p = bits.shape[1]
    if p < 2:
        return None
    i, j = np.triu_indices(p, 1)
    numer = np.zeros(len(i))
    weight = np.zeros(len(i))
    ok = np.ones(len(i), dtype=bool)
    for arm in (0, 1):
        rows = t == arm
        d, var, valid = arm_contrasts(bits[rows], y[rows], i, j)
        ok &= valid
        precision = 1 / var.clip(min=1e-12)
        numer += precision * d
        weight += precision
    z = np.where(ok, np.abs(numer) / np.sqrt(weight), 0.0)
    best = z.argmax()
    cutoff = np.sqrt(2 * np.log(p * (p - 1) / 0.01))
    if z[best] <= cutoff:
        return None
    return {
        "left": int(i[best]),
        "right": int(j[best]),
        "contrast": float(numer[best] / weight[best]),
        "ratio": float(z[best] / cutoff),
    }


def select(x, t, y, event):
    if len(x) != len(t) or len(t) != len(y):
        raise ValueError("screen only on context patients")
    boundaries = thresholds(x)
    bits = np.where(np.isfinite(x) & np.isfinite(boundaries), x > boundaries, np.nan)
    selected = {}
    for target, pair in [
        ("t", discover(bits, t)),
        ("y", outcome_scan(bits, t, y, event)),
    ]:
        if pair is not None:
            for k in ("left", "right"):
                pair[k + "_threshold"] = float(boundaries[pair[k]])
            selected[target] = pair
    return selected


def augment(x, n, selected):
    if not selected:
        return x, x
    pairs = {}
    for pair in selected.values():
        i, j = pair["left"], pair["right"]
        observed = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
        feature = (x[:, i] > pair["left_threshold"]) == (
            x[:, j] > pair["right_threshold"]
        )
        pairs[i, j] = np.where(observed, feature, np.nan).astype(np.float32)
    extra = np.stack(list(pairs.values()), axis=1)
    rng = np.random.default_rng(916024)
    sham = extra.copy()
    rng.shuffle(sham[:n])
    rng.shuffle(sham[n:])
    return np.column_stack([x, extra]), np.column_stack([x, sham])


def inputs(root, seed, variant):
    folder = root / str(seed) / variant
    prior = json.loads((folder / "design.json").read_text())["prior"]
    cases = ((m, d) for m, d in new_panels(prior) if m["panel"] != "v5")
    rows = [
        r
        for r in read(folder / "evaluation.jsonl")
        if r["split"] != "development" and r["panel"] != "v5"
    ]
    if len(rows) != 1008:
        raise ValueError("expected 1008 studies")
    for (meta, data), ref in zip(cases, rows, strict=True):
        if fingerprint(data) != ref["sha"] or any(meta[k] != ref[k] for k in meta):
            raise ValueError("expected matching comparison studies")
        yield meta, data, ref


def plan(root):
    out = root / "prescreen.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for i, (meta, (x, t, y, e, *_), ref) in enumerate(
            inputs(root, SEEDS[0], "base")
        ):
            selected = select(x[: len(t)], t, y, e)
            correct = {}
            if meta["panel"] in ("control", "structural"):
                truth = structural_key(meta["seed"])
                for k, pair in selected.items():
                    correct[k] = truth == {pair["left"], pair["right"]}
            row = dict(meta, sha=ref["sha"], selection=selected, correct=correct)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if (i + 1) % 72 == 0:
                f.flush()
                print("screened", i + 1, flush=True)
    tmp.replace(out)


def score(root, seed, variant, device):
    folder = root / str(seed) / variant
    out = folder / "prescreen.jsonl"
    if out.exists():
        raise FileExistsError(out)
    weights = folder / "research.pt"
    if (
        digest_file(weights)
        != json.loads((folder / "evaluation.json").read_text())["weights"]
    ):
        raise ValueError("weights changed since evaluation")
    m = model_for(
        torch.load(weights, map_location="cpu", weights_only=False), variant, device
    ).eval()
    planned = read(root / "prescreen.jsonl")
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for i, ((meta, data, ref), selection) in enumerate(
            zip(inputs(root, seed, variant), planned, strict=True)
        ):
            if ref["sha"] != selection["sha"]:
                raise ValueError("discovery applied to different study")
            selected = selection["selection"]
            if selected:
                values = augment(data[0], len(data[1]), selected)
                new = [evaluate(m, meta, x, *data[1:]) for x in values]
            else:
                new = [ref, ref]
            for label, r in zip(
                ("original", "expanded", "sham"), [ref, *new], strict=True
            ):
                f.write(
                    json.dumps(
                        dict(
                            meta,
                            mode=label,
                            changed=bool(selected),
                            **{
                                k: float(r[k])
                                for k in (
                                    "mse",
                                    "arm",
                                    "pate",
                                    "ate",
                                    "pvar",
                                    "cmse",
                                    "var",
                                )
                            },
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
            if (i + 1) % 144 == 0:
                print(variant, seed, i + 1, flush=True)
    tmp.replace(out)


def summarize_effects(root, seeds, variants):
    import pandas as pd

    table = []
    for v in variants:
        rows = []
        for seed in seeds:
            data = read(root / str(seed) / v / "prescreen.jsonl")
            if len(data) != 1008 * 3:
                raise ValueError("incomplete test")
            rows.extend(data)
        frame = pd.DataFrame(rows)
        groups = list(frame.groupby(["panel", "ot", "law", "obs"]))
        for (panel, ot), g in frame.groupby(["panel", "ot"]):
            groups.append(((panel, ot, "all", "all"), g))
        for (panel, ot, law, obs), data in groups:
            base = (
                data[data["mode"] == "original"].groupby("seed")[["mse", "arm"]].mean()
            )
            ix = np.random.default_rng(1846).integers(len(base), size=(5000, len(base)))
            for mode, g in data.groupby("mode"):
                cell = g.groupby("seed")[["mse", "arm"]].mean()
                if not cell.index.equals(base.index):
                    raise ValueError("expected paired populations")
                unit = SCALE[ot]
                row = {
                    "variant": v,
                    "panel": panel,
                    "ot": ot,
                    "law": law,
                    "obs": obs,
                    "mode": mode,
                    "studies": len(g) // len(seeds),
                    "populations": len(cell),
                    "changed": g.changed.mean(),
                    "mean_error": unit * (g.pate - g.ate).mean(),
                    "pred_sd": unit * np.sqrt(g.pvar.mean()),
                    "average": unit * np.sqrt(np.mean((g.pate - g.ate) ** 2)),
                }
                for label, k in [("cate", "mse"), ("arm", "arm")]:
                    row[label] = unit * np.sqrt(cell[k].mean())
                    row[label + "_diff"] = row[label] - unit * np.sqrt(base[k].mean())
                    delta = unit * (
                        np.sqrt(cell[k].to_numpy()[ix].mean(axis=1))
                        - np.sqrt(base[k].to_numpy()[ix].mean(axis=1))
                    )
                    row[label + "_lo"], row[label + "_hi"] = np.quantile(
                        delta, [0.025, 0.975]
                    )
                table.append(row)
    write(root / "analysis" / "prescreen.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("plan", "score", "summary"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument(
        "--variants", nargs="+", choices=("base", "all"), default=("base", "all")
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.stage == "plan":
        plan(args.root)
    elif args.stage == "score":
        disable_cudnn_attention()
        torch.set_num_threads(1)
        for v in args.variants:
            for s in args.seeds:
                score(args.root, s, v, args.device)
    else:
        summarize_effects(args.root, args.seeds, args.variants)
