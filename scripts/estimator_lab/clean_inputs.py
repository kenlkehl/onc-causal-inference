"""Development notes without the generated structured summary.

One pass over each history for readers using the same frozen vocabulary.
Learn documentation patterns in the context alone. Disease or outcome
measurement files are not used here.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.lexical import LexicalEncoder
from oci.estimator_lab.opposition import Opposition
from oci.estimator_lab.orient import Orientation
from oci.estimator_lab.phrases import Background
from oci.estimator_lab.visit_topics import VisitTopics

from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .text_inputs import read_records


@torch.inference_mode()
def neural(records, encoders, batch=128):
    vocab = next(iter(encoders.values())).vocab
    for m in encoders.values():
        if (
            not np.array_equal(m.vocab.words, vocab.words)
            or not np.array_equal(m.vocab.anchors, vocab.anchors)
            or m.vocab.recent != vocab.recent
        ):
            raise ValueError("different vocabularies")
    parts = {k: [] for k in encoders}
    for j in range(0, len(records), batch):
        x = np.concatenate([vocab.transform(z) for z in records[j : j + batch]])
        t = torch.as_tensor(x.astype(np.float16))
        for k, m in encoders.items():
            parts[k].append(m.forward_batch(t, batch=batch).numpy())
    return {k: np.vstack(v) for k, v in parts.items()}


def build(a):
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    readers = {k: LexicalEncoder.load(a.models / (k + ".pt")) for k in a.encoders}
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    bg = Background.load(a.background)
    start = time.monotonic()
    for i in a.indices:
        key = DEVELOP[i]
        rows = selection(groups[key], i)
        path = a.out / (key + ".npz")
        if path.exists():
            raise FileExistsError(path)
        histories = {j: remove_summary(r) for j, r in read_records(a.corpus, key, ids, rows)}
        items = [histories[j] for j in rows]
        n = 4096
        print(key, len(items), "read", round(time.monotonic() - start, 1), flush=True)
        data = neural(items, readers)
        print(key, "encoded", round(time.monotonic() - start, 1), flush=True)
        topics, docs = VisitTopics.fit(items[:n], k=a.k)
        data["visits"] = np.vstack([docs, topics.transform(items[n:])])
        print(
            key, "document groups", len(topics.axes), round(time.monotonic() - start, 1), flush=True
        )
        pairs = Opposition.fit(items[:n], bg, width=24)
        data["pairs"] = pairs.transform(items)
        print(key, "local", int(pairs.paired.sum()), round(time.monotonic() - start, 1), flush=True)
        np.savez_compressed(path, rows=rows, **data)


def read(folder, key, models=Path("lab/history"), specs=None):
    if specs is None:
        specs = {
            f"{name}_words_logcosh": [name]
            for name in ("scale128", "scale80", "denoise64", "balance96", "plain96")
        }
        specs["fused_logcosh"] = ["denoise64", "plain96"]
    with np.load(folder / (key + ".npz"), allow_pickle=False) as file:
        d = {key: file[key] for key in file.files}
    out = {k: d[k] for k in ("visits", "pairs")}
    for name, networks in specs.items():
        model = Orientation.load(models / (name + ".npz"))
        out[name] = model.apply(np.column_stack([d[k] for k in networks])).astype(np.float32)
    return d["rows"], out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--models", type=Path, default=Path("lab/history"))
    p.add_argument("--background", type=Path, default=Path("lab/local/base.npz"))
    p.add_argument("--out", type=Path, default=Path("lab/clean"))
    p.add_argument("--k", type=int, default=12)
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["scale128", "scale80", "denoise64", "balance96", "plain96"],
    )
    build(p.parse_args())
