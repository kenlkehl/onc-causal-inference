"""Learning directions on auxiliary patients only, with no named targets."""

import argparse
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import Orientation, residualize, signature, whitening
from oci.estimator_lab.tokens import Vocabulary

from .history import cohorts
from .train_text import blocks


def term_covariances(arrays, root, lex):
    """Cross-covariance between repeated lexical contexts and learned states.

    Stream the corpus to avoid materializing a large double-precision matrix.
    The encoder has already been fitted on these auxiliary patients.
    """
    _, c, keep, _ = cohorts(root)
    m = len(np.unique(c[keep]))
    vocab = Vocabulary.load(lex / "vocab.npz")
    stacked = np.column_stack(arrays).astype(np.float32)
    p = vocab.dimension
    cross = np.zeros((p, stacked.shape[1]))
    ss = np.zeros(p)
    total = np.zeros((m, p))
    groups = {key: i for i, key in enumerate(np.unique(c[keep]))}
    all_rows = np.flatnonzero(keep)
    start = 0
    for rows, x in blocks(root, lex, True):
        if not np.array_equal(rows, all_rows[start : start + len(rows)]):
            raise ValueError("unexpected row order")
        vals = x[:, 0].astype(np.float32)
        vals = np.nan_to_num(vals, copy=False)
        g = groups[c[rows[0]]]
        total[g] += vals.sum(0)
        ss += (vals * vals).sum(0)
        cross += vals.T @ stacked[start : start + len(rows)]
        start += len(rows)
    # Missing number values are zero here. Indicator counts in the vocabulary
    # preserve missingness separately.
    size = np.bincount(c[keep])[list(groups)]
    variance = ss - (total**2 / size[:, None]).sum(0)
    return cross / np.sqrt(np.maximum(variance[:, None], len(keep) * 1.0e-7) * len(all_rows))


def run(root, out, lex, models, studies, metrics, use_tasks=()):
    if set(use_tasks) - set(models) or bool(studies) != bool(use_tasks):
        raise ValueError("specify exactly which models may use auxiliary assignments and responses")
    _, pop, keep, _ = cohorts(root)
    rows = np.flatnonzero(keep)
    group = pop[keep]
    buf = []
    enc = []
    for model in models:
        x = np.load(out / (model + ".npy"))
        h = residualize(x[rows], group)
        w = whitening(h)
        buf.append(h @ w)
        enc.append((model, x, w))
    cov = term_covariances(buf, root, lex)
    print("shared term space", cov.shape, flush=True)
    v = None
    if studies:
        with np.load(studies, allow_pickle=False) as data:
            if set(data.files) != {"rows", "a", "y"} or not np.array_equal(rows, data["rows"]):
                raise ValueError("unexpected cohort")
            tasks = np.column_stack([data["a"], data["y"]])
        v = residualize(tasks, group)
        v /= np.maximum(v.std(0), 1.0e-6)
    offset = 0
    for (model, x, w), z in zip(enc, buf, strict=True):
        end = offset + w.shape[1]
        values = {"words": cov[:, offset:end]}
        if model in use_tasks:
            values["tasks"] = v.T @ z / len(v)
        for what, cross in values.items():
            for metric in metrics:
                axes = w @ signature(cross, metric=metric)
                direction = Orientation(x[rows].mean(0, dtype=np.float64), axes)
                name = model + "_" + what + "_" + metric
                direction.save(out / (name + ".npz"))
                np.save(out / (name + ".npy"), direction.apply(x).astype(np.float32))
                print(name, flush=True)
        offset = end


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--out", type=Path, default=Path("lab/history"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--studies", type=Path)
    p.add_argument("--use-tasks", nargs="+", default=[])
    p.add_argument("--metrics", nargs="+", default=["fourth", "logcosh", "polar"])
    a = p.parse_args()
    run(a.root, a.out, a.lex, a.models, a.studies, a.metrics, a.use_tasks)
