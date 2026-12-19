"""Factual inputs for matched text, observed series and their combination.

For development, reuse the pre-existing encoded matrices to make comparisons
on exactly the same text state. For new records apply the exported readers
directly. All text adaptation is restricted to treatment-fit patients.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import inference
from oci.note_learning.records import Histories
from oci.trajectory_learning import inference as series
from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .extra_views import encode
from .raw_histories import split
from .reader_holdout import CONTEXT, select
from .transport_features import NAMES, SHA, encode_numeric


def assembled(words, dates):
    if (
        words.ndim != 2
        or words.shape[1] != 144
        or dates.shape != (len(words), 64)
        or not np.isfinite(words).all()
        or not np.isfinite(dates).all()
    ):
        raise ValueError("incomplete modalities")
    return {
        "view_large": words,
        "view_series": dates,
        "view_shared": words[:, :80],
        "view_local": words[:, 80:],
    }


def combined(a, key, rows):
    source = a.text / a.group / (key + ".npz")
    obs = a.series / "develop" / (key + ".npz")
    with np.load(source) as f, np.load(obs) as g:
        if str(f["group"]) != a.group or str(g["group"]) != "develop":
            raise ValueError("incorrect text histories")
        np.testing.assert_array_equal(f["rows"], rows)
        np.testing.assert_array_equal(g["rows"], rows)
        x = assembled(f["learned_fusion"], g["learned_series"])
    return {"text": digest(source), "dates": digest(obs)}, x


def export(a):
    histories = a.models / NAMES["large"]
    temporal = a.models / NAMES["numeric"]
    if (
        digest(histories / "model.json") != SHA["large"]
        or digest(temporal / "model.json") != SHA["numeric"]
    ):
        raise ValueError("expected the portable readers")
    reader = inference.load(histories, device=a.device).reader
    other = series.load(temporal, device=a.device)
    tokenizer = digest(histories / "tokenizer.json")
    return reader, other, tokenizer


def fresh(a, models, key, rows):
    reader, temporal, tokenizer = models
    folder = a.extra / key
    history, ids = Histories.load(folder, tokenizer, "extra")
    np.testing.assert_array_equal(rows, ids)
    context = history.subset(np.arange(CONTEXT))
    query = history.subset(np.arange(CONTEXT, len(ids)))
    text = encode(reader, context, query)
    obs = Records.load(folder / "numeric.npz", rows, digest(a.root / "manifest.json"))
    dates = encode_numeric(temporal, obs)
    meta = {k: digest(folder / k) for k in ["records.npz", "tokens.bin", "numeric.npz"]}
    meta["readers"] = SHA
    return meta, assembled(text, dates)


def save(dest, meta, rows, group, matrices):
    dest.parent.mkdir(exist_ok=True, parents=True)
    provenance = json.dumps(meta, sort_keys=True)
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as f:
            if str(f["identity"]) != provenance or str(f["group"]) != group:
                raise ValueError("different records or reader")
            np.testing.assert_array_equal(f["rows"], rows)
            for k, values in matrices.items():
                np.testing.assert_allclose(
                    f[k], values, atol=1e-5, rtol=1e-5, equal_nan=True
                )
        return
    tmp = dest.with_suffix(".partial")
    with tmp.open("xb") as f:
        np.savez(f, rows=rows, group=group, identity=provenance, **matrices)
    tmp.replace(dest)


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    extra = a.group == "extra"
    if extra and torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    models = export(a) if extra else None
    for i in a.indices:
        groups = select(a.root) if extra else split(a.root, a.group)
        if i < 0 or i >= len(groups):
            raise ValueError("invalid population")
        key, rows = groups[i]
        meta, x = fresh(a, models, key, rows) if extra else combined(a, key, rows)
        save(a.out / a.group / (key + ".npz"), meta, rows, a.group, x)
        print(key, len(rows), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work/extra"))
    p.add_argument(
        "--series", type=Path, default=Path("lab/neural/combinedSeries/values")
    )
    p.add_argument("--text", type=Path, default=Path("lab/neural/dirPaired/values"))
    p.add_argument(
        "--group", choices=["develop", "indirect", "extra"], default="develop"
    )
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
