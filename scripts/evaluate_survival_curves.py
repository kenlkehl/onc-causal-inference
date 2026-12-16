"""Prepare matched synthetic comparisons or score frozen survival pilot heads."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.evaluation.reference_features import reference_matrices
from oci.evaluation.rmst import _predict_cox_rmst_arm, km_area
from oci.tabular_pfn.outcomes import normalize_rmst_followup
from oci.tabular_pfn.survival_curve import (
    ENDS,
    curve_values,
    encode_study,
    followup_support,
    observed_nll,
)
from scripts.pilot_survival_curves import MODES, head_inputs, load_head
from scripts.prepare_survival_curves import (
    ROOT,
    atomic_json,
    digest,
    load_backbone,
    provenance,
    set_device,
)
from scripts.survival_curve_challenges import PANELS, cases
from scripts.survival_curve_data import limit_context


@torch.inference_mode()
def scalar_pfn(model, data, horizon):
    """Usual direct RMST input, exposed to exactly the recorded follow-up."""
    c = data.checked()
    u, d = normalize_rmst_followup(data.days, data.event, horizon)
    device = next(model.parameters()).device

    def put(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    logits, _, scale, _ = model(
        put(c.x),
        put(c.treatment),
        put(u),
        put(c.query),
        M_ctx=put(c.missing),
        M_q=put(c.query_missing),
        event_ctx=put(d),
        outcome_type="rmst",
    )
    return model.risk_stats(logits, scale)[0].cpu().double().numpy() * horizon


def comparators(data, horizon, *, library):
    """Integrate arm KM and covariate-adjusted survival through a matched horizon."""
    c = limit_context(data, horizon)
    x, q = reference_matrices(c.x, c.query, 10.0)
    km = np.empty((len(q), 2))
    adjusted = np.empty_like(km)
    for a in (0, 1):
        sel = c.treatment == a
        u, d = c.days[sel], c.event[sel]
        km[:, a] = km_area(u, d, horizon)
        if library:
            # Use the project's CV-tuned, arm-stratified Cox benchmark.
            adjusted[:, a] = (
                _predict_cox_rmst_arm(x[sel], u, d, q, horizon, None)
                if d.sum() and x.shape[1]
                else km[:, a]
            )
        else:
            # The randomized diagnostics have just one binary feature.
            for j, profile in enumerate(c.query):
                same = sel & (c.x[:, 0] == profile[0])
                adjusted[j, a] = km_area(c.days[same], c.event[same], horizon)
    return km, adjusted


def encode_case(model, case):
    data = case.data
    h, *more = case.scalar_horizons
    assert h == case.meta["cutoff"]
    library = case.meta["panel"] == "library"
    risk, _ = followup_support(data, np.asarray(ENDS))
    km, adj = comparators(data, h, library=library)
    scalar = scalar_pfn(model, data, h)
    result = {
        "features": encode_study(model, data),
        "risk": risk,
        "s_truth": case.survival,
        "m_truth": case.means,
        "pfn": scalar,
        "km": km,
        "adjusted": adj,
    }
    if library:
        result["factual"] = np.stack(case.factual, axis=-1)
        # Year five is outside this checkpoint's training horizons. Keep
        # this extrapolation separate from the within-domain comparisons.
        # At cutoffs other than 730, use the corresponding matched horizon.
        result["extended_horizon"] = np.array(more[0] if more else h)
        result["pfn_extended"] = scalar_pfn(model, data, more[0]) if more else scalar
    return result


def prepare_panel(model, panel, index):
    rows, info = [], []
    for case in cases(panel, index):
        rows.append(encode_case(model, case))
        info.append(case.meta)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}, info


def _heads(models, sha, device, modes):
    heads = {}
    reference = None
    for mode in modes:
        head, ckpt = load_head(models / f"{mode}.pt", sha, device, mode)
        if ckpt["train"]["sources"] != provenance(sha)["sources"]:
            raise ValueError("Evaluation generator or encoder differs from training")
        match = {k: v for k, v in ckpt["config"].items() if k != "mode"}
        match["train"] = ckpt["train"]
        match["dev"] = ckpt["dev"]
        if reference is not None and match != reference:
            raise ValueError("Heads do not share the same training design")
        heads[mode] = head
        reference = match
    return heads


@torch.inference_mode()
def score_panel(heads, arrays):
    output = {k: v for k, v in arrays.items() if k not in ("features", "factual")}
    for mode, head in heads.items():
        features = torch.as_tensor(arrays["features"], device=head.horizons.device)
        raw = head(head_inputs(mode, features))
        if head.direct:
            output["m_" + mode] = raw.cpu().numpy()
            continue
        s, m = curve_values(raw)
        output["s_" + mode] = s.cpu().numpy()
        output["m_" + mode] = m.cpu().numpy()
        if "factual" in arrays:
            t, u, d = torch.as_tensor(arrays["factual"], device=raw.device).unbind(-1)
            output["nll_" + mode] = observed_nll(raw, t, u, d).cpu().numpy()
    return output


def _store(path, arrays, rows):
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError(f"Nonfinite prediction in {path}")
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays, info=json.dumps(rows, allow_nan=False))
    tmp.replace(path)


def read_record(base, entry):
    path = base / entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError("Corrupt curve evaluation record")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data if k != "info"}, json.loads(data["info"].item())


def _manifest(destination, config):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "manifest.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        if config != meta["config"]:
            raise ValueError("Existing evaluation configuration differs")
    else:
        meta = {"config": config, "records": {}}
        atomic_json(manifest, meta)
    return manifest, meta


def evaluate(args):
    prep = args.stage == "prepare"
    sha = digest(args.backbone)
    prov = provenance(sha)
    sources = [
        "oci/tabular_pfn/outcomes.py",
        "scripts/survival_curve_challenges.py",
        "oci/evaluation/rmst.py",
        "oci/evaluation/reference_features.py",
        "oci/evaluation/cate_baselines.py",
    ]
    prov.update(
        {"evaluation": digest(Path(__file__)), "ref_sha": {f: digest(ROOT / f) for f in sources}}
    )
    if prep:
        model = load_backbone(args.backbone, args.device)
        dest = args.cache
        config = {**prov, "device": args.device, "stage": "prepare"}
    else:
        if args.out is None or args.models is None:
            raise ValueError("Supply trained --models and --out")
        raw = json.loads((args.cache / "manifest.json").read_text())
        if raw["config"]["stage"] != "prepare" or any(
            raw["config"][k] != v for k, v in prov.items()
        ):
            raise ValueError("Precomputed features are incompatible with this evaluation")
        heads = _heads(args.models, sha, args.device, args.modes)
        dest = args.out
        config = {
            **prov,
            "device": args.device,
            "stage": "score",
            "models": {m: digest(args.models / f"{m}.pt") for m in args.modes},
        }
    manifest, meta = _manifest(dest, config)
    start = time.monotonic()
    for panel in args.panels:
        n = PANELS[panel] if args.limit is None else min(PANELS[panel], args.limit)
        if n < 1:
            raise ValueError("Expected a positive number of studies")
        for i in range(n):
            name = f"{panel}_{i:03d}"
            path = dest / (name + ".npz")
            if name in meta["records"]:
                entry = meta["records"][name]
                if path.name != entry["path"] or digest(path) != entry["sha256"]:
                    raise ValueError("Corrupt evaluation cache")
                if not prep and entry["input_sha256"] != raw["records"][name]["sha256"]:
                    raise ValueError("The encoded study has changed")
                continue
            link = {}
            if prep:
                arrays, info = prepare_panel(model, panel, i)
            else:
                entry = raw["records"][name]
                encoded, info = read_record(args.cache, entry)
                arrays = score_panel(heads, encoded)
                link = {"input_sha256": entry["sha256"]}
            _store(path, arrays, info)
            meta["records"][name] = {"path": path.name, "sha256": digest(path), **link}
            atomic_json(manifest, meta)
            if i == 0 or (i + 1) % 5 == 0 or i + 1 == n:
                print(
                    panel, i + 1, "of", n, "elapsed", round(time.monotonic() - start, 1), flush=True
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "score"))
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), default=list(PANELS))
    p.add_argument("--limit", type=int)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gpu-memory", type=float, default=0.12)
    args = p.parse_args()
    set_device(args.device, args.gpu_memory)
    evaluate(args)


if __name__ == "__main__":
    main()
