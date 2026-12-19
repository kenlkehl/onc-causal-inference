"""Evaluator side only. Check whether a hidden interaction reaches the model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.learned_study import rescreen, search

from .challenge import nuisance


@torch.no_grad()
def candidates(study, device):
    def tensor(x):
        return torch.tensor(x, device=device, dtype=torch.float32)

    x = tensor(study.x)
    a = tensor(study.a)
    y = tensor(study.y)
    y = (y - y.mean()) / y.std().clamp_min(1.0e-4)
    n = len(x)
    x = search.normalized(x, n)
    extra = x.new_empty((n, 0))
    tests = rescreen.adjusted(x, extra, a, y)
    broad = search.normalized(torch.tanh(1.4 * x), n, clip=2.5)
    held = tensor(study.query)
    q = search.normalized(
        torch.tanh(1.4 * search.normalized(torch.cat((tensor(study.x), held)), n)), n, clip=2.5
    )[n:]
    outputs = {}
    for label, channels in [("initial", tests[:, :4]), ("updated", tests)]:
        idx = search.search(broad, channels, 2, 32)
        outputs[label] = search.products(q, idx).cpu().numpy()
    return outputs


def statistic(x, t):
    d = x - x.mean(0)
    y = t - t.mean()
    return np.square(y @ d) / np.maximum(1.0e-12, (d * d).sum(0) * (y @ y))


def run(a):
    torch.set_num_threads(1)
    rows = []
    for i in range(24):
        for case in nuisance(i):
            predictions = candidates(case.study, a.device)
            truth = case.target[:, 1] - case.target[:, 0]
            for key, x in predictions.items():
                info = statistic(x, truth)
                pos = np.flatnonzero(info > 0.90)
                rows.append(
                    {
                        **case.labels,
                        "method": key,
                        "recovered": int(bool(len(pos))),
                        "top": int(pos[0] + 1) if len(pos) else 0,
                        "best": info.max(),
                        "prognosis": statistic(x, case.target.mean(1)).max(),
                    }
                )
        if i % 4 == 3:
            print(i + 1, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(a.path, mode="x", index=False)
    print(result.groupby(["law", "p", "method"])[["recovered", "best", "prognosis"]].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
