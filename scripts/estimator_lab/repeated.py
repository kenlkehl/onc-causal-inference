"""Orient an unsupervised reader from recurrent language in a new cohort.

Only patients used as context contribute to any learned language statistics.
Study treatments and outcomes never enter this phase.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories
from oci.representation_lab import repeated

from .confirm_models import digest
from .raw_histories import split
from .reader_features import save
from .reader_holdout import CONTEXT, select


def views(train, query, vocab, ranks, *, span=256):
    panel = repeated.Panel.from_notes(train, vocab)
    model = repeated.fit(panel, rank=span)
    x = panel.mean()
    test = repeated.Panel.from_notes(query, vocab).mean()
    summary = {"training": model.used, "dimensions": span}
    result = {}
    for corrected, name in [(False, "principal"), (True, "repeat")]:
        for rank in ranks:
            read, values = model.project(rank, corrected=corrected)
            z = read.encode(x)
            if not np.isfinite(z).all():
                raise ValueError("nonfinite patient coordinates")
            key = f"view_{name}{rank}"
            summary[key] = [float(values[0]), float(values[rank - 1])]
            result[key] = np.concatenate([z, read.encode(test)]).astype(np.float32)
    return result, summary


def run(a):
    if len(set(a.ranks)) != len(a.ranks):
        raise ValueError("duplicate ranks")
    vocab = vocabulary(a.data / "tokenizer.json").get_vocab_size()
    code = digest(a.data / "tokenizer.json")
    start = time.perf_counter()
    groups = select(a.root) if a.group == "extra" else split(a.root, a.group)
    for i in a.indices:
        if not 0 <= i < len(groups):
            raise ValueError("unknown site")
        key, rows = groups[i]
        source = (a.extra if a.group == "extra" else a.data / a.group) / key
        info = {
            "tokenizer": code,
            "language": digest(Path(repeated.__file__)),
            "driver": digest(Path(__file__)),
            "inputs": digest(source / "records.npz"),
            "raw": digest(source / "tokens.bin"),
            "ranks": a.ranks,
            "span": a.span,
            "context": CONTEXT,
        }
        target = a.out / a.group / (key + ".npz")
        if target.is_file():
            with np.load(target) as f:
                ident = json.loads(str(f["identity"]))
                if ident["settings"] != info or str(f["group"]) != a.group:
                    raise ValueError("another measurement method or source in cache")
                np.testing.assert_array_equal(f["rows"], rows)
            continue
        records, ids = Histories.load(source, code, a.group)
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], np.sort(rows))
        pos = order[np.searchsorted(ids[order], rows)]
        result, summary = views(
            records.subset(pos[:CONTEXT]),
            records.subset(pos[CONTEXT:]),
            vocab,
            a.ranks,
            span=a.span,
        )
        save(target, {"settings": info, "fit": summary}, rows, a.group, result)
        print(key, summary, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work/extra"))
    p.add_argument(
        "--group", choices=["develop", "indirect", "extra"], default="develop"
    )
    p.add_argument("--span", type=int, default=256)
    p.add_argument("--ranks", type=int, nargs="+", default=[64, 144])
    run(p.parse_args())
