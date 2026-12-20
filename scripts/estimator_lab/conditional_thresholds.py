"""Read three thresholds per trajectory from an existing conditional distribution."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import trajectory_posterior as tp

from . import extra_panel, reader_eval
from . import product_records as inputs
from . import (
    trajectory_fit as fit,
)
from . import (
    trajectory_mentions as notes,
)
from . import (
    trajectory_project as previous,
)
from .confirm_models import digest


@torch.no_grad()
def signs(model, data):
    """Signed probability of exceeding each quartile, using only input features."""
    data.check()
    x = data.inputs.reshape(-1, tp.INPUT)
    out = []
    for start in range(0, len(x), 8192):
        q = torch.as_tensor(
            x[start : start + 8192], device=next(model.parameters()).device
        )
        prob = model(q).softmax(-1)
        out.append(
            torch.stack([2 * prob[..., j:].sum(-1) - 1 for j in (2, 4, 6)], dim=-1)
            .cpu()
            .numpy()
        )
    return np.concatenate(out).reshape(*data.percentiles.shape, 3)


def one(model, a, site):
    ids, keys, ref = previous.forecasts(a.base, site, "full")
    obs = notes.open_predictions(a.base / "notes", site, ids)
    data = tp.prepare(obs, fit.N)
    if tuple(data.keys) != tuple(keys):
        raise ValueError("new measurement set")
    values = signs(model, data)
    if (
        values.shape != (*ref["soft"].shape, 3)
        or not np.allclose(values[..., 1], ref["soft"], atol=2e-5, rtol=0)
        or not np.isfinite(values).all()
        or (np.diff(values, axis=-1) > 1e-5).any()
    ):
        raise ValueError("different reference forecasts")
    order = np.argsort(keys)
    return values[:, order].reshape(len(ids), -1, 3)


def build(a):
    original = inputs.verify(a.product / "inputs")
    a.out.mkdir(exist_ok=True, parents=True)
    if (a.out / "prepared.json").exists():
        print(extra_panel.checksum(verify(a.out)))
        return
    torch.set_num_threads(1)
    start = monotonic()
    model, spec = fit.load(a.base, a.device)
    parts = []
    for site in inputs.DEVELOP:
        if site in spec["assignment"]:
            raise ValueError("previously fitted site")
        values = one(model, a, site)
        parts.append(values)
        print(site, values.shape, round(monotonic() - start, 1), flush=True)
    rng = np.random.default_rng(8258136)
    n = inputs.CONTEXT[-1]
    rows = rng.permutation(len(parts) * fit.N)[:n]
    order = rng.permutation(parts[0].shape[1])
    allx = np.vstack(
        (
            np.vstack([x[: fit.N] for x in parts])[rows],
            np.vstack([x[fit.N :] for x in parts]),
        )
    )[:, order]
    with np.load(a.product / "inputs/soft.npz", allow_pickle=False) as data:
        current = data["values"]
    dev = float(np.max(abs(allx[..., 1] - current)))
    if dev > 2e-5:
        raise ValueError("incompatible ordering of records")
    # Preserve exactly the previously scored median predictions, including
    # any last-bit differences between GPU and CPU arithmetic.
    allx[..., 1] = current
    allx[..., 0] = np.maximum(allx[..., 0], current)
    allx[..., 2] = np.minimum(allx[..., 2], current)
    path = a.out / "values.npy"
    np.save(path, np.ascontiguousarray(allx))
    entry = {
        "code": reader_eval.file_sha(
            [
                Path(__file__),
                *[Path(k.__file__) for k in (inputs, fit, previous, notes, tp)],
            ]
        ),
        "source": extra_panel.checksum(original),
        "model": digest(a.base / "model.pt"),
        "data": digest(path),
        "mdiff": dev,
    }
    extra_panel.put(a.out / "prepared.json", entry)
    print(extra_panel.checksum(verify(a.out)), dev, flush=True)


def verify(out):
    stamp = json.loads((out / "prepared.json").read_text())
    if (
        stamp["code"]
        != reader_eval.file_sha(
            [
                Path(__file__),
                *[Path(k.__file__) for k in (inputs, fit, previous, notes, tp)],
            ]
        )
        or digest(out / "values.npy") != stamp["data"]
    ):
        raise ValueError("different study inputs")
    return stamp


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("lab/reader_work/probability"))
    p.add_argument(
        "--product", type=Path, default=Path("lab/reader_work/product_trials")
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    build(p.parse_args())
