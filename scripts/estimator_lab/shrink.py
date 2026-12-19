"""Audit study-level shrinkage using independent randomized factual outcomes.

Only the relative loss of differences between patients is assessed here.
The control and treatment means are constructed after mixing, so clipping
can still affect calibration. The same validation episodes were used for
early stopping. This is internal development evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oci.estimator_lab import information
from oci.estimator_lab.network import channel_weights, load

from .fit import load as data_blocks


def apply_scale(model, scale, *, residual=False, overlap=False, wide=False):
    if (
        str(model["format"]) != "arm_mixer_v2"
        or str(model.get("shrinkage", "free")) not in ("informed", "free")
        or "evidence_scale" in model
    ):
        raise ValueError("expected an unregularized or information-augmented v2 model")
    scale = np.asarray(scale)
    if (
        scale.shape not in [(), (3,)]
        or not np.isfinite(scale).all()
        or scale.min() < 0
        or scale.max() > 4
    ):
        raise ValueError("invalid scale")
    return {
        **model,
        "evidence_scale": np.asarray(scale, dtype=np.float64),
        "residual_check": np.asarray(residual),
        **({"overlap_adjustment": np.asarray(True)} if overlap else {}),
        **({"wide_only": np.asarray(True)} if wide else {}),
    }


def compare(x, info, w, g, c, grid, *, residual=False, overlap=False, wide=False):
    # Deviation from study mean eliminates all intercept coordinates.
    k = w.shape[-1]
    g = g[:, 1, 0, k:, k:] - g[:, 1, 1, k:, k:]
    c = c[:, 1, 0, k:] - c[:, 1, 1, k:]
    g = (g + g.transpose(0, 2, 1)) / 2.0
    risk = []
    for scale in grid:
        mult = information.attenuation(
            x, scale=scale, residual=residual, overlap=overlap, wide=wide
        )
        u = w[:, 3] * mult
        u[:, 2] += 1.0 - u.sum(1)
        quadratic = np.einsum("bi,bij,bj->b", u, g, u)
        linear = np.einsum("bi,bi->b", u, c)
        risk.append(quadratic - 2.0 * linear)
    loss = np.array(risk).T
    n = info[:, 1]
    # Restore integer arm counts before splitting studies at 125.
    minority = np.rint(n * np.minimum(info[:, 4], 1.0 - info[:, 4]))
    groups = {"all": np.ones(len(x), bool), "limited": minority < 125, "ample": minority >= 125}
    for k, tag in enumerate(["binary", "continuous", "rmst"]):
        groups[tag] = info[:, 0] == k
        groups[tag + "_limited"] = groups[tag] & groups["limited"]
    out = {}
    for key, selected in groups.items():
        values = loss[selected]
        if len(values) < 2:
            continue
        diff = values - values[:, :1]
        out[key] = {
            "n": len(values),
            "risk": values.mean(0).tolist(),
            "change": diff.mean(0).tolist(),
            "se": (diff.std(0, ddof=1) / np.sqrt(len(values))).tolist(),
        }
    return out


def inputs(file, primary, supplement):
    report = json.loads(file.with_suffix(".json").read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest() != report["weight_sha256"]:
        raise ValueError("different weights")
    n, m = report["initial"], report["limited"]
    data = data_blocks(primary, n, True)
    hold = np.random.default_rng(7102).random(n) < 0.18
    if m:
        extra = data_blocks(supplement, m, True, limited=True)
        data = {k: np.concatenate([data[k], extra[k]]) for k in data}
        hold = np.r_[hold, np.random.default_rng(536834).random(m) < 0.18]
    if report["supported_only"]:
        ok = data["info"][:, -1] > 0
        data = {k: v[ok] for k, v in data.items()}
        hold = hold[ok]
    if (
        hashlib.sha256(b"".join(a.tobytes() for a in data.values())).hexdigest()
        != report["input_sha256"]
        or hold.sum() != report["validation"]
    ):
        raise ValueError("different studies or split")
    return {k: v[hold] for k, v in data.items()}


def run(a):
    model = load(a.file)
    original = hashlib.sha256(a.file.read_bytes()).hexdigest()
    scale_grid = [0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6]
    if a.report:
        if a.report.exists():
            raise FileExistsError(a.report)
        data = inputs(a.file, a.primary, a.supplement)
        z = data["features"]
        w = np.stack([channel_weights(row, model) for row in z])
        results = compare(
            z,
            data["info"],
            w,
            data["gram"],
            data["rhs"],
            scale_grid,
            residual=a.residual,
            overlap=a.overlap,
            wide=a.wide,
        )
        for tag, values in results.items():
            print(
                tag,
                values["n"],
                np.round(1000 * np.array(values["risk"]), 3),
                round(1000 * values["se"][4], 3),
                flush=True,
            )
        a.report.write_text(
            json.dumps(
                {
                    "grid": scale_grid,
                    "model": original,
                    "results": results,
                    "residual": a.residual,
                    "overlap": a.overlap,
                    "wide": a.wide,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    for weight in a.scales + a.by_endpoint:
        suffix = "_".join(str(round(k * 100)) for k in np.atleast_1d(weight))
        label = ("w" if a.wide else "") + ("o" if a.overlap else "") + ("r" if a.residual else "s")
        out = a.file.with_name(a.file.stem + f"_{label}{suffix}.npz")
        if out.exists():
            raise FileExistsError(out)
        np.savez_compressed(
            out,
            **apply_scale(model, weight, residual=a.residual, overlap=a.overlap, wide=a.wide),
            parent_sha256=original,
        )
        print(out, hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--primary", type=Path, default=Path("lab/broad"))
    p.add_argument("--supplement", type=Path, default=Path("lab/support"))
    p.add_argument("--scales", nargs="+", type=float, default=[])
    p.add_argument("--report", type=Path)
    p.add_argument("--residual", action="store_true")
    p.add_argument("--overlap", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--by-endpoint", action="append", type=float, nargs=3, default=[])
    run(p.parse_args())
