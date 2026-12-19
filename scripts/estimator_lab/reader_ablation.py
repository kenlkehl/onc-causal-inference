"""Does the learned projection itself add value beyond the rest of the reader?

A matched, randomly initialized network receives the same input vocabulary
and normalization as the fitted one. Its orientation also uses unlabeled
auxiliary observations. No treatment, outcome, role or documentation
measurement labels enter the embedding comparison.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.lexical import LexicalEncoder
from oci.estimator_lab.orient import Orientation, residualize, signature, whitening

from .clean_inputs import neural
from .coverage import remove_summary
from .directions import term_covariances
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .text_inputs import read_records
from .train_text import blocks

VIEWS = ("pairs+visits", "random+pairs+visits", "unrotated+pairs+visits", "large+visits")


def control(fitted):
    net = LexicalEncoder(
        fitted.vocab, dim=fitted.direct.out_features, hidden=fitted.project.out_features
    )
    net.center.copy_(fitted.center)
    net.scale.copy_(fitted.scale)
    return net.eval()


@torch.inference_mode()
def orientation(net, root, lex):
    _, pop, keep, _ = cohorts(root)
    raw = []
    rows = []
    for ids, x in blocks(root, lex, True):
        t = torch.as_tensor(x[:, 0].copy())
        rows.append(ids)
        raw.extend([net.forward_batch(s).numpy() for s in t.split(128)])
    if not np.array_equal(np.concatenate(rows), np.flatnonzero(keep)):
        raise ValueError("unexpected training patients")
    raw = np.vstack(raw)
    centered = residualize(raw, pop[keep])
    w = whitening(centered)
    cov = term_covariances([centered @ w], root, lex)
    return Orientation(raw.mean(0, dtype=np.float64), w @ signature(cov, metric="logcosh"))


def build(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    fitted = LexicalEncoder.load(a.model)
    torch.manual_seed(986041)
    net = control(fitted)
    a.out.mkdir(parents=True, exist_ok=False)
    transform = orientation(net, a.root, a.lex)
    print(
        "auxiliary directions",
        transform.matrix.shape,
        round(time.monotonic() - start, 2),
        flush=True,
    )
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    for i, key in enumerate(DEVELOP):
        rows = selection(groups[key], i)
        histories = {j: remove_summary(r) for j, r in read_records(a.corpus, key, ids, rows)}
        enc = neural([histories[j] for j in rows], {"trained": fitted, "control": net})
        with np.load(a.clean / (key + ".npz"), allow_pickle=False) as file:
            if not np.array_equal(file["rows"], rows):
                raise ValueError("different histories")
            np.testing.assert_array_equal(enc["trained"], file["scale128"])
        value = transform.apply(enc["control"]).astype(np.float32)
        np.savez_compressed(a.out / (key + ".npz"), rows=rows, random=value)
        print(key, value.shape, round(time.monotonic() - start, 1), flush=True)


def comparison(i, folder=Path("lab/ablation"), clean=Path("lab/clean")):
    from .clean_panel import inputs

    raw, names, values = inputs(i, folder=clean)
    path = DEVELOP[i] + ".npz"
    with (
        np.load(folder / path, allow_pickle=False) as x,
        np.load(clean / path, allow_pickle=False) as t,
    ):
        if not np.array_equal(x["rows"], t["rows"]):
            raise ValueError("different histories")
        values.update(random=x["random"], unrotated=t["scale128"])
    return raw, names, values


def studies(i):
    from .clean_panel import studies as cases

    yield from cases(i, views=VIEWS, reader=comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("lab/history/scale128.pt"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--clean", type=Path, default=Path("lab/clean"))
    p.add_argument("--out", type=Path, default=Path("lab/ablation"))
    build(p.parse_args())
