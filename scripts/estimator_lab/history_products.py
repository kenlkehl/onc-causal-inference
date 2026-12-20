"""How much information about composed summaries survived a particular reader?

Diagnostic only. Decode *all* pre-index channel summaries and all prespecified
cuts. Neither study assignments nor responses are used, and there is no
export of individual records or of any clinical decoder.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.trajectory_learning.observations import Records

from . import path_composition as combine
from . import path_panel, path_study, reader_panel
from .history import DEVELOP

TRANSFORMS = (0.35, 0.5, 0.65)
SUMMARIES = ("recent", "change", "bend", "scatter")
DEFINITIONS = {
    "recent": ("recent",),
    "change": ("change",),
    "bend": ("bend",),
    "scatter": ("scatter",),
    "change_fluctuation": ("change", "scatter"),
    "recent_step": ("recent_step",),
    "change_step": ("change_step",),
    "bend_step": ("bend_step",),
    "two_steps": ("recent_step", "change_step"),
    "three_steps": ("recent_step", "change_step", "bend_step"),
}
VIEWS = {
    "notes": path_panel.VIEWS["text"],
    "numeric_pfn": path_panel.VIEWS["pfn"],
    "note_curves": path_panel.VIEWS["curves"],
    "series_curves": path_panel.VIEWS["recorded"],
    "merged": "view_large+view_cut",
    "large_pfn": "view_large+view_pfn_full",
}


def definitions(z, n):
    """Reference columns for diagnostics, with moments defined on context only."""
    if z.ndim != 3 or z.shape[2] != 4 or z.shape[1] < 3 or not 2 <= n < len(z):
        raise ValueError("need multiple channels, four summaries and a query sample")
    values = {}
    for j, key in enumerate(SUMMARIES):
        v = z[:, :, j]
        values[key] = v[:, :, None]
        if j < 3:
            cuts = np.quantile(v[:n], TRANSFORMS, axis=0).T
            high = (v[:, :, None] > cuts).astype(float)
            scale = high[:n].std(0)
            if np.min(scale) < 0.035:
                raise ValueError("collapsed threshold")
            values[key + "_step"] = (high - high[:n].mean(0)) / scale
    return values


def decode(features, targets, n):
    """Fit once on every numeric summary. Return diagnostic query reconstructions."""
    y = np.column_stack([z[:n].reshape(n, -1) for z in targets.values()])
    mu = y.mean(0)
    x = reader_panel.canonical(features, n)
    sigma = x[:n].std(0)
    ok = sigma > 1.0e-8
    x = ((x[:, ok] - x[:n, ok].mean(0)) / sigma[ok]).clip(-6.0, 6.0)
    x -= x[:n].mean(0)
    g = x[:n].T @ x[:n] + 0.03 * n * np.eye(x.shape[1])
    scores = mu + x[n:] @ np.linalg.solve(g, x[:n].T @ (y - mu))
    k = 0
    out = {}
    for name, a in targets.items():
        if len(a) != len(features):
            raise ValueError("incompatible patient panels")
        p = a.shape[1] * a.shape[2]
        out[name] = scores[:, k : k + p].reshape(a[n:].shape)
        k += p
    return out


def study(actual, forecast):
    for name, factors in DEFINITIONS.items():
        a = [actual[k] for k in factors]
        p = [forecast[k] for k in factors]
        yield {
            "measure": name,
            "products": int(
                np.prod([t.shape[2] * (t.shape[1] - j) for j, t in enumerate(a)])
            ),
            **combine.evaluate(a, p),
        }


def run(a):
    start = time.monotonic()
    n = reader_panel.N
    parts = []
    for i, key in enumerate(DEVELOP):
        folders = list(path_panel.folders(a)) + [a.work / "tree/values/develop"]
        original = [s for k, s in VIEWS.items() if k != "large_pfn"]
        base, _ = reader_panel.payload(i, folders, original)
        # The two sizes expose the same field name, so read each size separately.
        alt, _ = reader_panel.payload(
            i, [folders[0], a.work / "whole/pfn/values/develop"], [VIEWS["numeric_pfn"]]
        )
        base[VIEWS["large_pfn"]] = alt[VIEWS["numeric_pfn"]]
        with np.load(folders[0] / (key + ".npz"), allow_pickle=False) as f:
            rows = f["rows"]
        records = Records.load(a.series / (key + ".npz"), rows)
        z = path_study.Paths.collect(records, n).z
        targets = definitions(z, n)
        actual = {k: v[n:] for k, v in targets.items()}
        for label, name in VIEWS.items():
            forecast = decode(base[name], targets, n)
            for values in study(actual, forecast):
                parts.append(
                    {"cohort": key, "reader": label, "channels": z.shape[1], **values}
                )
            print(i, label, round(time.monotonic() - start, 2), flush=True)
    frame = pd.DataFrame(parts)
    a.summary.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.summary / "site.csv", index=False)
    means = frame.groupby(["reader", "measure"]).mean(numeric_only=True)
    means.to_csv(a.summary / "averages.csv")
    print(len(frame), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--out", type=Path, default=Path("lab/reader_work/pathway"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    run(p.parse_args())
