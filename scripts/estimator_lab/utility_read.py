"""Pair a learned distributional reader with the full-history encoder."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.usage import LocalStudy, Usage

from .population_prior import load
from .raw_histories import split


def filehash(weights, info, n, rank, power):
    version = hashlib.sha256(weights.read_bytes())
    version.update(str((info, n, rank, power)).encode())
    return version.hexdigest()


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.24)
    models = {}
    identity = None
    for name in a.models:
        path = a.base / name / "best.pt"
        net, meta = Usage.load(path, device=device)
        version = meta["info"]
        if identity is not None and identity != version:
            raise ValueError("different training populations")
        identity = version
        models[name] = (path, net)
    vocab = identity["tokenizer"]
    background, sha = load(a.background, identity["fit"], vocab)
    if sha != identity["background_sha"]:
        raise ValueError("background mismatch")
    n = 4096
    for group in a.groups:
        items = split(a.root, group)
        for i in a.indices:
            key, ids = items[i]
            file = key + ".npz"
            with np.load(a.data / group / file) as f:
                if (
                    str(f["group"]) != group
                    or str(f["sha"]) != vocab
                    or int(f["n"]) != n
                    or int(f["vocab"]) != identity["vocab"]
                ):
                    raise ValueError("different context")
                np.testing.assert_array_equal(ids, f["ids"])
                x = torch.as_tensor(f["values"], device=device)
                parts = f["units"].astype(np.int64)
                prior = torch.as_tensor(background.stats(parts), device=device)
                units = torch.as_tensor(parts, device=device)
            with np.load(a.shared / group / file) as f:
                np.testing.assert_array_equal(ids, f["rows"])
                if str(f["group"]) != group:
                    raise ValueError("different cohort")
                h = f["learned_basis"]
                initial = str(f["model"])
            local = LocalStudy.context(x[:n], units, prior)
            for name, (path, model) in models.items():
                dst = a.base / (a.prefix + name) / "values" / group / file
                dst.parent.mkdir(exist_ok=True, parents=True)
                version = filehash(path, initial, n, a.rank, a.power)
                if dst.exists():
                    with np.load(dst) as f:
                        if str(f["model"]) != version or str(f["group"]) != group:
                            raise ValueError("different configuration")
                        np.testing.assert_array_equal(f["rows"], ids)
                    continue
                space = local.project(model, x[:n], rank=a.rank, power=a.power)
                z = space.apply(x).cpu().numpy()
                u = np.column_stack((h, z))
                if not np.isfinite(u).all():
                    raise ValueError("missing or invalid history")
                temp = dst.with_suffix(".partial")
                with temp.open("wb") as f:
                    np.savez(
                        f, rows=ids, group=group, model=version, learned_local=z, learned_fusion=u
                    )
                temp.replace(dst)
                c = space.read.coefficients.square().sum(-1)
                print(
                    group,
                    key,
                    name,
                    z.shape,
                    "effective terms",
                    round(1.0 / float(c.square().sum()), 1),
                    flush=True,
                )
                del space
            del local, x, h


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--base", type=Path, default=Path("lab/neural"))
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--shared", type=Path, default=Path("lab/neural/axesrelative/values"))
    p.add_argument("--background", type=Path, default=Path("lab/similarity/other"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--prefix", default="")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--power", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=["additive", "marginal", "frequency"])
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    run(p.parse_args())
