"""Trace known synthetic interactions without changing the model's selected inputs.

Run after fitting. The network sees X, treatment and factual outcomes. After
conditioning, decode the simulated column permutation and compare the screen,
the contrast evidence, the learned multiplier and the regression prediction.
"""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.model import _build_pairs_context
from scripts.evaluate_pfn_v5_pilot import panels

from .analyze import read
from .assignment import structural_key
from .bayes import bayes_gate
from .estimator import Estimator
from .evaluate import fingerprint
from .nested import cases as nested_cases
from .panels import new_panels
from .run import SEEDS, digest_file


class Trace(Estimator):
    def _host_slots(self, *args, **kwargs):
        # The attention stage is scored in the main comparison. Stop after
        # building the regressions. This memory is only for _query_solver_stats.
        return None

    def _context_pair_multiplier(
        self, inputs, x, mask, treatment, t_res, y_res, pairs, a, b
    ):
        self.probe = x, mask, treatment, t_res, y_res
        return super()._context_pair_multiplier(
            inputs, x, mask, treatment, t_res, y_res, pairs, a, b
        )

    def evidence(self, mem, cols):
        x, mask, t, t_res, y_res = self.probe
        a, b = torch.tensor(sorted(cols), device=x.device).view(2, 1)
        pairs = _build_pairs_context(x, mem.valid_col, a, b)[0]
        minimum = self.log_lam_tau.exp().min().clamp(0.05, 5e5)
        gate, p, ok = bayes_gate(x, mask, t, t_res, y_res, pairs, a, b, minimum)

        def has(left, right):
            return ((left == a) & (right == b)) | ((left == b) & (right == a))

        selected = has(mem.cate_pair_a, mem.cate_pair_b)
        nuisance = has(mem.nuis_pair_a, mem.nuis_pair_b)
        if self.use_bayes and selected.any():
            torch.testing.assert_close(
                gate, mem.g_ptau[selected], atol=0.002, rtol=0.02
            )
        return {
            "shortlisted": int(selected.any()),
            "nuisance": int(nuisance.any()),
            "p_contrast": float(p[:, 2:].sum() * ok[0]),
            "p_common": float(p[0, 1] * ok[0]),
            "multiplier": float(mem.g_ptau[selected].max()) if selected.any() else 0.0,
            "shadow_multiplier": float(gate[0]),
            "max_other": float(mem.g_ptau[~selected].max()),
        }

    def _query_attention(self, *args, **kwargs):
        return 0.0, 0.0

    def _final_arm_logits(self, logits, scale, base_delta, delta_shift):
        def units(desired):
            if scale.outcome_type == "continuous":
                return scale.center + scale.grid_scale * desired
            return desired

        self.raw = units(self.desired(scale, base_delta))
        self.shifted = units(self.desired(scale, base_delta + delta_shift))
        self.hist = self.risk_stats(logits, scale)[0]
        return logits

    @torch.inference_mode()
    def inspect(self, meta, case):
        def tensor(a):
            return torch.as_tensor(a, device=self.centers.device, dtype=torch.float32)

        x, t, y, event, control, effect, unit = case
        n = len(t)
        x = tensor(x)
        mem, scale = self.condition(
            x[:n],
            tensor(t),
            tensor(y),
            M_ctx=x[:n].isnan().float(),
            inference_batch_size=128,
            outcome_type=meta["ot"],
            event_ctx=tensor(event) if event is not None else None,
        )
        raw = self._query_solver_stats(x[n:], x[n:].isnan().float(), mem)
        self.query(x[n:], mem, scale, M_q=x[n:].isnan().float())
        # Both generators draw independent bits followed by the same column shuffle.
        details = {}
        if meta["panel"] in ("control", "structural"):
            cols = structural_key(meta["seed"], n=n, p=x.shape[1])
            details = self.evidence(mem, cols)
        truth = effect.astype(float) / unit
        oracle0 = control.astype(float) / unit
        oracle = np.column_stack([oracle0, oracle0 + truth])
        for stage in ("raw", "shifted", "hist"):
            mu = getattr(self, stage).cpu().double().numpy() / unit
            diff = mu[:, 1] - mu[:, 0]
            errors = diff - truth
            details[stage + "_pvar"] = float(diff.var())
            details[stage + "_cov"] = float(
                np.mean((diff - diff.mean()) * (truth - truth.mean()))
            )
            details[stage + "_mse"] = float(np.mean(errors**2))
            details[stage + "_cmse"] = float(np.var(errors))
            details[stage + "_pate"] = float(diff.mean())
            details[stage + "_arm"] = float(np.mean((oracle - mu) ** 2))
        tau = raw[10]
        if meta["ot"] == "continuous":
            tau = tau * scale.grid_scale
        est = tau.cpu().double().numpy() / unit
        return dict(
            meta,
            **details,
            regression_cov=float(np.mean((est - est.mean()) * (truth - truth.mean()))),
            regression_mse=float(np.mean((est - truth) ** 2)),
            truth_var=float(truth.var()),
        )


def cases(prior, nested=None):
    yield from islice(panels(None, 12), 36)
    yield from new_panels(prior)
    if nested is not None:
        yield from nested_cases(nested)


def inspect(root, seed, name, device):
    folder = root / str(seed) / name
    weights = folder / "research.pt"
    if (
        digest_file(weights)
        != json.loads((folder / "evaluation.json").read_text())["weights"]
    ):
        raise ValueError("weights changed since scoring")
    ckpt = torch.load(weights, weights_only=False, map_location="cpu")
    prior = dict(ckpt["prior"], role_hint_prob=0.0)
    model = Trace.from_checkpoint(ckpt, device).eval()
    del ckpt
    model.use_bayes = name in ("bayes", "all")
    model.use_head = name == "all"
    reference = [
        r
        for r in read(folder / "evaluation.jsonl")
        if r["panel"] == "exact" or r["split"] != "development"
    ]
    nested = json.loads((root / "nested.json").read_text())["populations"]
    reference += read(folder / "nested.jsonl")
    out = folder / "mechanism.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for i, ((meta, case), main) in enumerate(
            zip(cases(prior, nested), reference, strict=True), start=1
        ):
            if any(main[k] != v for k, v in meta.items()) or main["sha"] != fingerprint(
                case
            ):
                raise ValueError("case mismatch in readout decomposition")
            details = model.inspect(meta, case)
            details["sha"] = main["sha"]
            if meta["panel"] == "nested":
                details["panel"] = "nested_" + str(meta["n"])
            if meta["panel"] == "exact":
                np.testing.assert_allclose(
                    main["solver"], details["raw_pate"], atol=1e-5
                )
            for k in ("mse", "cmse", "pate", "arm", "cov", "ate"):
                details["final_" + k] = main[k]
            f.write(
                json.dumps(details, default=lambda x: x.item(), allow_nan=False) + "\n"
            )
            if i % 54 == 0:
                print(seed, name, i, flush=True)
    tmp.replace(out)


def summarize(root, seeds, variants):
    import pandas as pd

    from .analyze import SCALE, write

    rows, exact = [], []
    for variant in variants:
        data = []
        for seed in seeds:
            records = read(root / str(seed) / variant / "mechanism.jsonl")
            if len(records) != 1452:
                raise ValueError("missing mechanism study")
            data.extend(dict(r, train=seed) for r in records)
        df = pd.DataFrame(data)
        for (n, law), test in df[df.panel == "exact"].groupby(["seed", "law"]):
            values = test.groupby("obs").mean(numeric_only=True)
            exact.append(
                dict(
                    variant=variant,
                    n=n,
                    law=law,
                    **{
                        stage: 50
                        * (
                            values.loc[1, stage + "_pate"]
                            - values.loc[-1, stage + "_pate"]
                        )
                        for stage in ("raw", "shifted", "hist", "final")
                    },
                )
            )
        others = df[df.panel != "exact"]
        subsets = [*others.groupby(["panel", "ot", "law", "obs"])]
        for (panel, ot), g in others.groupby(["panel", "ot"]):
            subsets.append(((panel, ot, "all", "all"), g))
        for (panel, ot, law, obs), g in subsets:
            scale = SCALE[ot]
            var = g.truth_var.mean()
            result = {
                "variant": variant,
                "panel": panel,
                "ot": ot,
                "law": law,
                "obs": obs,
                "count": len(g),
                "populations": g.seed.nunique(),
                "shortlist": g.shortlisted.mean(),
                "nuisance": g.nuisance.mean(),
                "multiplier": g.multiplier.mean(),
                "p_contrast": g.p_contrast.mean(),
                "p_common": g.p_common.mean(),
                "majority": (g.p_contrast > 0.5).mean()
                if g.p_contrast.notna().any()
                else None,
                "regression_amplitude": g.regression_cov.mean() / var
                if var > 1.0e-12
                else None,
                "final_amplitude": g.final_cov.mean() / var if var > 1.0e-12 else None,
            }
            for stage in ("raw", "shifted", "hist", "final"):
                result[stage + "_cate"] = scale * np.sqrt(g[stage + "_mse"].mean())
                result[stage + "_arm"] = scale * np.sqrt(g[stage + "_arm"].mean())
                result[stage + "_mean_error"] = (
                    scale * (g[stage + "_pate"] - g.final_ate).mean()
                )
                result[stage + "_gain"] = (
                    100 * (1 - g[stage + "_cmse"].mean() / var)
                    if var > 1.0e-12
                    else None
                )
            rows.append(result)
    write(root / "analysis" / "mechanism.csv", rows)
    write(root / "analysis" / "sensitivity.csv", exact)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument(
        "--variants",
        nargs="+",
        choices=["base", "bayes", "all"],
        default=("base", "bayes", "all"),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.summary:
        summarize(args.root, args.seeds, args.variants)
        raise SystemExit
    torch.set_num_threads(1)
    for s in args.seeds:
        for v in args.variants:
            inspect(args.root, s, v, args.device)
