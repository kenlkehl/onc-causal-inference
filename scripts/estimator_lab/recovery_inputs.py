"""Make disjoint pretreatment pairs and trial embeddings for a measurement experiment.

Only this preparation step reconstructs the original random rotation.
Measurement direction fitting receives anonymous matrices.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import extra_panel, reader_eval
from . import product_records as base
from .confirm_models import digest

FULL = 4096
READERS = ("rotated", "amount", "masked")
FILES = (*READERS, "pairs", "original")


def split(n, groups, q, m, cols):
    if m >= n * groups or min(n, groups, q, m, cols) < 1:
        raise ValueError("wrong split")
    rng = np.random.default_rng(8258136)
    order = rng.permutation(n * groups)
    perm = rng.permutation(cols)
    rotation = np.linalg.qr(rng.normal(size=(cols, cols)))[0]
    pred = np.arange(n * groups, (n + q) * groups)
    return order[m:], np.concatenate((order[:m], pred)), perm, rotation


def reshape_views(blocks, pfn, n, m):
    if len(blocks) != len(pfn):
        raise ValueError("missing readers")
    nsites = len(blocks)
    q = len(blocks[0][0]) - n
    width = blocks[0][-1]["soft"][0].size
    learn, trial, perm, rotation = split(n, nsites, q, m, width)
    people = []
    out = {"amount": [], "masked": [], "scores": [], "paired": []}
    for (ids, keys, fields), d in zip(blocks, pfn, strict=True):
        if (
            not np.array_equal(ids, d["rows"])
            or len(ids) != q + n
            or keys != blocks[0][1]
        ):
            raise ValueError("inconsistent people or measurements")
        people.extend(ids)
        for k, v in [
            ("amount", "view_linked_pfn_hidden"),
            ("masked", "view_linked_masked_hidden"),
        ]:
            out[k].append(d[v])
        g = fields["distribution"]
        signs = np.where(np.isfinite(g), np.where(g >= 0.5, 1.0, -1.0), 0.0)
        for key, a in (("paired", signs), ("scores", fields["soft"])):
            out[key].append(a.reshape(len(ids), width)[:, perm])
    if len(set(people)) != len(people) or np.intersect1d(learn, trial).size:
        raise ValueError("overlapping people")

    def combine(values):
        if not all(len(block) == q + n for block in values):
            raise ValueError("incompatible shape")
        x = np.vstack([*[a[:n] for a in values], *[a[n:] for a in values]])
        if not np.all(np.isfinite(x)):
            raise ValueError("nonfinite inputs")
        return np.ascontiguousarray(x, np.float32)

    items = {k: combine(v) for k, v in out.items()}
    items["rotated"] = np.asarray(items["scores"] @ rotation, np.float32)
    return {
        **{
            k: {"historical": items[k][learn], "trial": items[k][trial]}
            for k in READERS
        },
        "pairs": {"target": items["paired"][learn], "site": learn // n},
        "original": {"trial": items["scores"][trial]},
    }


def check(out):
    doc = json.loads((out / "ready.json").read_text())
    if (
        doc["make"] != digest(Path(__file__))
        or set(doc["values"]) != set(FILES)
        or any(digest(out / (k + ".npz")) != code for k, code in doc["values"].items())
    ):
        raise ValueError("changed preparation")
    return doc


def build(a):
    folder = a.out / "inputs"
    if (folder / "ready.json").exists():
        print(extra_panel.checksum(check(folder)))
        return
    folder.mkdir(exist_ok=True, parents=True)
    reference = base.verify(a.product / "inputs")
    blocks = []
    pfn = []
    source = {}
    for name in base.DEVELOP:
        block = base.align(a, name)
        blocks.append(block)
        f = a.hidden / "develop" / (name + ".npz")
        source[name] = digest(f)
        with np.load(f, allow_pickle=False) as z:
            pfn.append(dict(z))
    items = reshape_views(blocks, pfn, base.N, base.CONTEXT[-1])
    for key, view in (("original", "soft"), ("rotated", "rotate")):
        with np.load(a.product / "inputs" / (view + ".npz"), allow_pickle=False) as g:
            if not np.array_equal(g["values"], items[key]["trial"]):
                raise ValueError("changed trial representation")
    if len(items["pairs"]["target"]) != FULL:
        raise ValueError("different historical count")
    for k, values in items.items():
        np.savez(folder / (k + ".npz"), **values)
    info = {
        "make": digest(Path(__file__)),
        "upstream": extra_panel.checksum(reference),
        "hidden": source,
        "code": reader_eval.file_sha([Path(base.__file__)]),
        "values": {k: digest(folder / (k + ".npz")) for k in FILES},
    }
    extra_panel.put(folder / "ready.json", info)
    print(extra_panel.checksum(check(folder)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("lab/reader_work/probability"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data"))
    p.add_argument(
        "--product", type=Path, default=Path("lab/reader_work/product_trials")
    )
    p.add_argument(
        "--hidden", type=Path, default=Path("lab/reader_work/paired_numbers/values")
    )
    build(p.parse_args())
