"""Compare raw and smoothed vocabulary coordinates under a learned metric."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.usage import LocalStudy, Usage
from oci.note_learning.volume import Coordinates

from .confirm_models import digest
from .population_prior import load
from .raw_histories import split


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    models = []
    for reader in a.models:
        path = a.path / reader / "best.pt"
        m, meta = Usage.load(path, a.device)
        spec = meta["info"]
        reference, bg = load(a.background, spec["fit"], spec["tokenizer"])
        if spec["background_sha"] != bg:
            raise ValueError("changed reference")
        if models and (
            models[0][3]["tokenizer"] != spec["tokenizer"] or models[0][3]["background_sha"] != bg
        ):
            raise ValueError("incompatible readers")
        models.append((reader, m, digest(path), spec))
    for group in a.groups:
        population = split(a.root, group)
        for i in a.indices:
            key, rows = population[i]
            file = key + ".npz"
            with np.load(a.data / group / file) as f, np.load(a.shared / group / file) as h:
                n = int(f["n"])
                if (
                    str(f["group"]) != group
                    or str(h["group"]) != group
                    or n != 4096
                    or str(f["sha"]) != spec["tokenizer"]
                ):
                    raise ValueError("wrong study or vocabulary")
                np.testing.assert_array_equal(rows, f["ids"])
                np.testing.assert_array_equal(rows, h["rows"])
                shared = h["learned_basis"]
                version = str(h["model"])
                u = f["units"].astype(np.int64)
                x = torch.as_tensor(f["values"], device=a.device)
            ref = torch.as_tensor(reference.stats(u), device=a.device)
            ctx = LocalStudy.context(x[:n], torch.as_tensor(u, device=a.device), ref)
            for name, model, ident, _ in models:
                folder = a.path / ("volume" + name) / "values" / group
                folder.mkdir(exist_ok=True, parents=True)
                out = folder / file
                marker = ident + version + str((a.power, a.rank))
                if out.exists():
                    with np.load(out) as f:
                        np.testing.assert_array_equal(rows, f["rows"])
                        if str(f["model"]) != marker or str(f["group"]) != group:
                            raise ValueError("cache mismatch")
                    continue
                read = Coordinates.fit(ctx, model, x[:n], rank=a.rank, power=a.power)
                raw = read.apply(x).cpu().numpy()
                soft = read.apply(x, smooth=True).cpu().numpy()
                if not np.isfinite(raw).all() or not np.isfinite(soft).all():
                    raise ValueError("invalid inputs")
                tmp = out.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(
                        f,
                        group=group,
                        rows=rows,
                        model=marker,
                        learned_narrow=np.column_stack((shared, raw[:, :64])),
                        learned_raw=np.column_stack((shared, raw)),
                        learned_soft=np.column_stack((shared, soft)),
                        learned_compact=np.column_stack((shared, soft[:, :64])),
                    )
                tmp.replace(out)
                print(group, key, name, raw.shape, flush=True)
            del x, ctx


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--background", type=Path, default=Path("lab/similarity/other"))
    p.add_argument("--shared", type=Path, default=Path("lab/neural/dirTight/values"))
    p.add_argument("--path", type=Path, default=Path("lab/neural"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--power", type=float, default=2.0)
    p.add_argument("--rank", type=int, default=160)
    p.add_argument("--groups", nargs="+", choices=["develop", "indirect"], default=["develop"])
    p.add_argument("--models", nargs="+", default=["additive", "regional"])
    run(p.parse_args())
