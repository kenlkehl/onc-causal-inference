"""Evaluation only. Can a study-local measurement retain a hidden trait?

The clinical table never enters the fitted inputs. A diagnostic is allowed
to pick the best coordinate by association on context people, then measure
accuracy on other people. The program outputs only aggregate accuracies and
ranks, and does not train or update a predictor.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.note_learning.usage import LocalStudy, Usage
from oci.note_learning.utility import loadings

from .clean_panel import N, inputs
from .history import DEVELOP
from .measurement_probe import factors
from .population_prior import load


@torch.no_grad()
def best(x, y, n):
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not 2 <= n < len(x):
        raise ValueError("misaligned measurements")
    # Find the best individual predictor in the context. Evaluate its
    # fitted slope and intercept on separate people.
    mx = x[:n].mean(0)
    my = y[:n].mean(0)
    sy = y[:n] - my
    scale = (x[:n].var(0, correction=0) * n).clamp_min(1.0e-8)
    cov = (x[:n] - mx).T @ sy
    j = (cov.square() / scale[:, None]).argmax(0)
    slope = cov[j, torch.arange(len(j), device=x.device)] / scale[j]
    pred = (x[n:, j] - mx[j]) * slope + my
    denom = ((y[n:] - my) ** 2).mean(0).clamp_min(1.0e-9)
    return 1 - ((y[n:] - pred) ** 2).mean(0) / denom, j


@torch.no_grad()
def panel(a, model, background, i, group):
    raw, names, _ = inputs(i)
    key = DEVELOP[i]
    target = factors(i, raw, names)
    names = [law + "_" + str(j + 1) for law, z in target.items() for j in range(z.shape[1])]
    y = torch.as_tensor(np.column_stack(list(target.values())), device=a.device, dtype=torch.float)
    label = key + ".npz"
    with np.load(a.data / group / label) as f, np.load(a.local / group / label) as k:
        np.testing.assert_array_equal(f["ids"], k["rows"])
        if (
            str(f["sha"]) != background.tokenizer
            or int(f["n"]) != N
            or str(f["group"]) != group
            or str(k["group"]) != group
        ):
            raise ValueError("inconsistent reader")
        units = f["units"].astype(np.int64)
        x = torch.as_tensor(f["values"], device=a.device)
        z = torch.as_tensor(k["learned_local"], device=a.device, dtype=torch.float)
    ref = torch.as_tensor(background.stats(units), device=a.device)
    method = LocalStudy.context(x[:N], torch.as_tensor(units, device=a.device), ref)
    score = model.predict(method.profile)
    w = loadings(score, method.stats.active, power=2.0)
    ranks = w.square().sum(1).argsort(descending=True).argsort() + 1
    full = method.stats.apply(x)
    raw, which = best(full.flatten(1), y, N)
    combined = (full * w).sum(2)
    scaled, ids = best(combined, y, N)
    local, _ = best(z, y, N)
    for j, name in enumerate(names):
        yield {
            "cohort": key,
            "group": group,
            "measurement": name,
            "before": raw[j].item(),
            "raw_rank": ranks[which[j] // 3].item(),
            "after": scaled[j].item(),
            "learned_rank": ranks[ids[j]].item(),
            "compressed": local[j].item(),
        }


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    model, meta = Usage.load(a.model, a.device)
    m = meta["info"]
    background, sha = load(a.background, m["fit"], m["tokenizer"])
    if sha != m["background_sha"]:
        raise ValueError("changed reference corpus")
    data = []
    for group in a.groups:
        for i in a.indices:
            data.extend(panel(a, model, background, i, group))
            print(group, DEVELOP[i], flush=True)
    a.out.mkdir(exist_ok=False, parents=True)
    frame = pd.DataFrame(data)
    frame.to_csv(a.out / "detail.csv", index=False)
    frame.groupby(["group", "measurement"]).mean(numeric_only=True).to_csv(a.out / "overall.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--model", type=Path, default=Path("lab/neural/additive/best.pt"))
    p.add_argument("--local", type=Path, default=Path("lab/neural/p2additive/values"))
    p.add_argument("--background", type=Path, default=Path("lab/similarity/other"))
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    run(p.parse_args())
