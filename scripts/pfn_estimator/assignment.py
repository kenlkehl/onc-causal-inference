"""Supplement the estimator comparison with an assignment-only falsification test.

The selected product depends on context covariates and treatment only.
Neither the outcome, the query distribution nor the oracle enters the scan.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.unified_challenge import clinical_studies
from scripts.evaluate_pfn_v5_pilot import controls, evaluate
from scripts.pfn_v5_pilot import disable_cudnn_attention

from .panels import structural
from .run import SEEDS, digest_file, model_for


def discover(x, treatment, alpha=0.01):
    """Select the strongest binary assignment contrast above a simultaneous bound."""
    p = x.shape[1]
    t = np.asarray(treatment, dtype=float)
    if len(t) != len(x) or not np.isin(t, [0, 1]).all() or not 0.0 < alpha < 1.0:
        raise ValueError("expected context rows, binary treatment and 0 < alpha < 1")
    yes = x == 1
    no = x == 0
    binary = (yes | no | np.isnan(x)).all(axis=0) & yes.any(axis=0) & no.any(axis=0)
    cols = np.flatnonzero(binary)
    if len(cols) < 2:
        return None
    a, b = np.triu_indices(len(cols), 1)
    contrast = np.zeros(len(a))
    inv = np.zeros(len(a))
    ok = np.ones(len(a), dtype=bool)
    # One block of the cross table at a time. Absent entries enter no cell.
    bits = [np.ascontiguousarray(m[:, cols], dtype=float) for m in (no, yes)]
    for j, z in enumerate(bits):
        for k, h in enumerate(bits):
            if j > k:
                continue
            counts = z.T @ h
            totals = z.T @ (h * t[:, None])
            for u, v in [(a, b)] if j == k else [(a, b), (b, a)]:
                count = counts[u, v]
                ok &= count >= 16
                den = count.clip(min=1)
                contrast += (1 if j == k else -1) * totals[u, v] / den
                inv += 1 / den
    bound = np.sqrt(np.log(p * (p - 1) / alpha) * inv / 32)
    score = np.where(ok, abs(contrast) / (4 * bound), 0.0)
    best = score.argmax()
    if score[best] <= 1.0:
        return None
    return {
        "left": int(cols[a[best]]),
        "right": int(cols[b[best]]),
        "contrast": float(contrast[best] / 4),
        "bound": float(bound[best]),
        "ratio": float(score[best]),
    }


def product(x, selected):
    a, b = x[:, selected["left"]], x[:, selected["right"]]
    return np.where(
        np.isfinite(a) & np.isfinite(b), (a == b).astype(np.float32), np.nan
    )


def observed_mean(y, event):
    if not len(y):
        raise ValueError("empty cell")
    if event is None:
        return y.mean()
    if np.any(y < 0) or np.any(y > 1):
        raise ValueError("expected normalized follow-up")
    # Risk sets include failures and censoring at the same time.
    times, indices, counts = np.unique(y, return_counts=True, return_inverse=True)
    risk = np.cumsum(counts[::-1])[::-1]
    survival = np.cumprod(1 - np.bincount(indices, weights=event) / risk)
    if times[-1] < 1 and survival[-1] > 0:
        return np.nan
    return np.diff(np.r_[0, times, 1]) @ np.r_[1, survival]


def standardize(group, t, y, event):
    """Simple adjustment given binary groups, only for clean structural controls."""
    if not np.isfinite(group).all():
        return np.nan
    context = group[: len(t)]
    query = group[len(t) :]
    total = 0.0
    for bit in (0, 1):
        for arm in (0, 1):
            rows = (context == bit) & (t == arm)
            if not rows.any():
                return np.nan
            avg = observed_mean(y[rows], event[rows] if event is not None else None)
            total += (2 * arm - 1) * avg * np.mean(query == bit)
    return total


def structural_key(seed, n=2048, p=500):
    # For scoring screen recall only. Replay the initial draws of structural().
    rng = np.random.default_rng(seed)
    rng.integers(0, 2, (n + 128, p), dtype=np.int8)
    order = rng.permutation(p)
    return set(np.flatnonzero(np.isin(order, [1, 2])))


def scans():
    def assignment_cases():
        for j in range(12):
            for gen, seed in ((controls, 641310 + j), (structural, 976532 + j)):
                for meta, (x, t, *_) in gen(seed):
                    yield meta, x[: len(t)], t
        for j in range(24):
            seed = 745240 + j
            for obs in (0, 1):
                for row in clinical_studies(
                    seed,
                    1280,
                    128,
                    randomized=not obs,
                    sign=(-1.0) ** j,
                    widths=(32 if j % 4 in (0, 3) else 500,),
                ):
                    meta = {
                        "panel": "clinical",
                        "seed": seed,
                        "obs": obs,
                        "law": row["law"],
                        "ot": row["endpoint"],
                    }
                    yield meta, row["X"][:1280], row["t"][:1280]

    cache = {}
    for meta, x, t in assignment_cases():
        h = hashlib.sha256()
        for arr in (x, t):
            h.update(str((arr.dtype, arr.shape)).encode())
            h.update(np.ascontiguousarray(arr).data)
        key = h.hexdigest()
        if key not in cache:
            cache[key] = discover(x, t)
        pair = cache[key]
        record = dict(meta, context=key, found=int(pair is not None), true_pair=None)
        if pair:
            record.update(pair)
            if meta["panel"] == "structural":
                record["true_pair"] = int(
                    structural_key(meta["seed"]) == {pair["left"], pair["right"]}
                )
        yield record


def selected_gate(mem, selected):
    def gate(name):
        a = getattr(mem, name + "_pair_a")
        b = getattr(mem, name + "_pair_b")
        left, right = selected["left"], selected["right"]
        return ((a == left) & (b == right)) | ((a == right) & (b == left))

    found = gate("nuis")
    effect = gate("cate")
    return {
        "in_nuisance": int(found.any()),
        "in_effect": int(effect.any()),
        "g_adjust": float(mem.g_per[found].max()) if found.any() else None,
        "g_outcome": float(mem.g_pm[found].max()) if found.any() else None,
        "g_effect": float(mem.g_ptau[effect].max()) if effect.any() else None,
    }


def alternatives(x, t, selected):
    g = product(x, selected)
    sham = g.copy()
    rng = np.random.default_rng(916024)
    rng.shuffle(sham[: len(t)])
    rng.shuffle(sham[len(t) :])
    return [
        ("native", x),
        ("product", np.column_stack([x, g])),
        ("sham", np.column_stack([x, sham])),
    ]


def check_case(model, meta, data, selection):
    x, t, y, event, *_ = data
    selected = discover(x[: len(t)], t)
    if selected is None or any(
        not np.isclose(selection[k], v) for k, v in selected.items()
    ):
        raise ValueError("assignment scan changed")
    group = product(x, selected)
    ref = standardize(group, t, y, event)
    crude = observed_mean(
        y[t == 1], event[t == 1] if event is not None else None
    ) - observed_mean(y[t == 0], event[t == 0] if event is not None else None)
    for mode, values in alternatives(x, t, selected):
        details = {}

        def on_forward(module, inputs, output, details=details, mode=mode):
            mem = output[-1]
            details.update(selected_gate(mem, selected))
            if mode != "native":
                pos = mem.nuis_idx == x.shape[1]
                if pos.any():
                    details["new_g_er"] = float(mem.g_er_lin[pos].max())
                    details["new_g_m"] = float(mem.g_m_lin[pos].max())

        handle = model.register_forward_hook(on_forward)
        try:
            row = evaluate(model, meta, values, *data[1:])
        finally:
            handle.remove()
        yield dict(
            row,
            **details,
            mode=mode,
            standardized=float(ref) if np.isfinite(ref) else None,
            crude=float(crude) if np.isfinite(crude) else None,
        )


def run(root, device, seeds, variant="base"):
    dest = root / "assignment" / variant
    dest.mkdir(exist_ok=True, parents=True)
    cases = [
        r
        for r in (
            json.loads(line)
            for line in (root / "assignment" / "screen.jsonl").read_text().splitlines()
        )
        if r["panel"] == "structural" and r["found"]
    ]
    selected = {(r["seed"], r["law"], r["ot"]): r for r in cases}
    for seed in seeds:
        folder = root / str(seed) / variant
        ckpt = folder / "research.pt"
        sha = digest_file(ckpt)
        if sha != json.loads((folder / "evaluation.json").read_text())["weights"]:
            raise ValueError("reference weights have changed")
        model = model_for(
            torch.load(ckpt, weights_only=False, map_location="cpu"), variant, device
        ).eval()
        outfile = dest / f"check_{seed}.jsonl"
        if outfile.exists():
            raise FileExistsError(outfile)
        tmp = outfile.with_suffix(".tmp")
        count = 0
        with tmp.open("w") as f:
            for j in range(12):
                for meta, data in structural(976532 + j):
                    key = meta["seed"], meta["law"], meta["ot"]
                    if key not in selected:
                        continue
                    for row in check_case(model, meta, data, selected[key]):
                        f.write(
                            json.dumps(
                                dict(row, train=seed, variant=variant, weights=sha),
                                default=lambda x: x.item(),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        count += 1
                f.flush()
                print(seed, j + 1, count, flush=True)
        if count != 3 * len(selected):
            raise ValueError("incomplete diagnostic")
        tmp.replace(outfile)
        del model


def summarize(root, seeds, variant="base"):
    import pandas as pd

    from .analyze import SCALE, read, write

    dest = root / "assignment" / variant
    dest.mkdir(exist_ok=True, parents=True)
    screens = [
        r
        for r in read(root / "assignment" / "screen.jsonl")
        if r["found"] and r["panel"] == "structural"
    ]
    outcomes = []
    for seed in seeds:
        folder = root / str(seed) / variant
        weights = json.loads((folder / "evaluation.json").read_text())["weights"]
        native = {
            (r["seed"], r["law"], r["ot"]): r
            for r in read(folder / "evaluation.jsonl")
            if r["panel"] == "structural"
        }
        checks = read(dest / f"check_{seed}.jsonl")
        expected = {
            (r["seed"], r["law"], r["ot"], mode)
            for r in screens
            for mode in ("native", "sham", "product")
        }
        for r in checks:
            key = r["seed"], r["law"], r["ot"]
            expected.remove((*key, r["mode"]))
            if (
                r["weights"] != weights
                or r["train"] != seed
                or r["var"] != 0.0
                or r["ate"] != 0.0
            ):
                raise ValueError("different reference fit or nonnull outcome")
            if r["mode"] == "native":
                for k in ("mse", "arm", "pate", "pvar"):
                    np.testing.assert_allclose(
                        r[k], native[key][k], rtol=1.0e-3, atol=1.0e-5
                    )
        if expected:
            raise ValueError("incomplete reference scores")
        outcomes.extend(checks)
    data = pd.DataFrame(outcomes)
    table = []
    for (law, ot), group in data.groupby(["law", "ot"]):
        units = SCALE[ot]
        m = group.groupby(["mode", "seed"])[
            ["mse", "arm", "pate", "pvar", "standardized", "crude"]
        ].mean()
        base = m.loc["native"]
        ix = np.random.default_rng(1846).integers(len(base), size=(5000, len(base)))
        for mode in ("native", "sham", "product"):
            f = m.loc[mode]
            assert f.index.equals(base.index)

            def root_mean(a, units=units):
                return units * np.sqrt(a.mean())

            def rmse_boot(a, units=units, ix=ix):
                return units * np.sqrt(a.to_numpy()[ix].mean(1))

            lo, hi = np.quantile(rmse_boot(f.mse) - rmse_boot(base.mse), [0.025, 0.975])
            cells = group[group["mode"] == mode]
            table.append(
                {
                    "law": law,
                    "ot": ot,
                    "mode": mode,
                    "populations": len(base),
                    "fits": len(seeds),
                    "cate": root_mean(f.mse),
                    "difference": root_mean(f.mse) - root_mean(base.mse),
                    "lower": lo,
                    "upper": hi,
                    "mean_error": units * f.pate.mean(),
                    "average": root_mean(cells.pate**2),
                    "pred_sd": root_mean(f.pvar),
                    "arm": root_mean(f.arm),
                    "crude": units * f.crude.mean(),
                    "standardized": units * f.standardized.mean(),
                    "standardization_rmse": root_mean(f.standardized**2),
                    "supported": int(f.standardized.notna().sum()),
                    "n_nuis": int(cells.in_nuisance.sum()),
                    "n_eff": int(cells.in_effect.sum()),
                    "n_cases": len(cells),
                }
            )
    write(dest / "comparison.csv", table)
    print(pd.DataFrame(table).round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["scan", "score", "summary"])
    p.add_argument("--variant", choices=("base", "all"), default="base")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    if args.stage == "scan":
        rows = list(scans())
        if Counter(r["panel"] for r in rows) != {
            "clinical": 576,
            "structural": 216,
            "control": 216,
        }:
            raise ValueError("incomplete panel")
        out = args.root / "assignment"
        out.mkdir(exist_ok=True, parents=True)
        (out / "screen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(
            Counter((r["panel"], r["law"], r["true_pair"]) for r in rows if r["found"])
        )
    elif args.stage == "summary":
        summarize(args.root, args.seeds, args.variant)
    else:
        disable_cudnn_attention()
        torch.set_num_threads(1)
        run(args.root, args.device, args.seeds, args.variant)
