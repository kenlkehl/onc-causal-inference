"""Apply learned neighborhood attention to development histories."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.attention import Axis
from oci.learned_axes.context import Neighborhoods
from oci.note_learning.usage import LocalStudy, Usage

from .confirm_models import digest
from .population_prior import load
from .raw_histories import split


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    torch.set_float32_matmul_precision("highest")
    model, info = Axis.load(a.path / "best.pt", a.device)
    prior, meta = Usage.load(a.prior, a.device)
    if digest(a.prior) != info["prior"] or meta["info"]["fit"] != info["fit"]:
        raise ValueError("different measurement estimator")
    ref, version = load(a.background, info["fit"], info["tokenizer"])
    if info["background_sha"] != version:
        raise ValueError("different reference vocabulary")
    ident = digest(a.path / "best.pt")
    for group in a.groups:
        cohorts = split(a.root, group)
        for i in a.indices:
            key, rows = cohorts[i]
            file = key + ".npz"
            out = a.path / "values" / group / file
            out.parent.mkdir(parents=True, exist_ok=True)
            with np.load(a.data / group / file) as f, np.load(a.shared / group / file) as h:
                n = int(f["n"])
                if (
                    str(f["group"]) != group
                    or str(h["group"]) != group
                    or n != 4096
                    or str(f["sha"]) != info["tokenizer"]
                ):
                    raise ValueError("unexpected population")
                np.testing.assert_array_equal(rows, f["ids"])
                np.testing.assert_array_equal(rows, h["rows"])
                shared = h["learned_basis"]
                marker = ident + str(h["model"])
                if out.exists():
                    with np.load(out) as g:
                        np.testing.assert_array_equal(rows, g["rows"])
                        if str(g["model"]) != marker or str(g["group"]) != group:
                            raise ValueError("cache mismatch")
                    continue
                u = f["units"].astype(np.int64)
                x = torch.as_tensor(f["values"], device=a.device)
            bg = torch.as_tensor(ref.stats(u), device=a.device)
            ctx = LocalStudy.context(x[:n], torch.as_tensor(u, device=a.device), bg)
            train = ctx.stats.apply(x[:n])
            graph, _ = Neighborhoods.fit(
                train,
                ctx.profile,
                ctx.stats.active,
                prior,
                rank=info["rank"],
                neighbors=info["neighbors"],
                power=info["power"],
            )
            w = model(graph.features, graph.corr)
            anchor = (w * graph.corr[:, 0]).sum(-1)
            values = (
                torch.cat([graph.transform(train, w), graph.transform(ctx.stats.apply(x[n:]), w)])
                .cpu()
                .numpy()
            )
            if not np.isfinite(values).all():
                raise ValueError("invalid prediction")
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as g:
                np.savez(
                    g,
                    group=group,
                    rows=rows,
                    model=marker,
                    learned_compact=np.column_stack([shared, values[:, :64]]),
                    learned_fusion=np.column_stack([shared, values[:, :160]]),
                    learned_extended=np.column_stack([shared, values]),
                )
            tmp.replace(out)
            print(
                group,
                key,
                values.shape,
                round(float(anchor.mean()), 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            del x, ctx, train, graph, _


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--prior", type=Path, default=Path("lab/neural/additive/best.pt"))
    p.add_argument("--background", type=Path, default=Path("lab/similarity/other"))
    p.add_argument("--shared", type=Path, default=Path("lab/neural/dirTight/values"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--groups", nargs="+", choices=["develop", "indirect"], default=["develop"])
    run(p.parse_args())
