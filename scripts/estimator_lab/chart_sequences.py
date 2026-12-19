"""Apply one learned reader to the existing benchmark histories.

Reuse the benchmark program to construct each condition before passing
the histories to the same reader used by the individual prediction API.
This command does not load recorded clinical variables or study outcomes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .chart_check import N, Q, records
from .chart_inputs import load_notes
from .confirm_models import digest
from .history import CHECK

CONDITIONS = ("text", "indirect")
PRIMARY = "0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf"


def masked_source(root, corpus, design, i):
    """Reproduce each matched benchmark input, including its decimal supplement."""
    key, rows = records(root, i)
    if key != "melanoma_q03":
        return load_notes(root, corpus, i, remove_from=design)
    from .chart_decimals import numeric_terms, read_records, scrub

    terms, numeric = numeric_terms(
        json.loads((design / key / "cohort.json").read_text())["disease_features"]
    )
    if not numeric:
        raise ValueError("expected the numeric writer instructions")
    lookup = json.loads((root / "train" / "patient_ids.json").read_text())
    data = {j: scrub(group, terms)[0] for j, group in read_records(corpus, key, lookup, rows)}
    return key, rows, [data[j] for j in rows]


def read_source(a, i, condition):
    from oci.note_learning.reader import vocabulary
    from oci.note_learning.records import Histories, encode_histories

    key, rows = records(a.root, i)
    vocabulary_path = a.model / "tokenizer.json"
    sha = digest(vocabulary_path)
    dest = a.cache / condition / key
    path = dest / "records.npz"
    if path.exists():
        _, actual = Histories.load(dest, sha, condition)
        np.testing.assert_array_equal(actual, rows)
        return
    if condition == "indirect" and a.design is None:
        raise ValueError("need original benchmark source for the masking condition")
    if condition == "indirect":
        k, idx, items = masked_source(a.root, a.corpus, a.design, i)
    else:
        k, idx, items = load_notes(a.root, a.corpus, i)
    if k != key or len(items) != N + Q:
        raise ValueError("different histories")
    np.testing.assert_array_equal(idx, rows)
    study = encode_histories(items, vocabulary(vocabulary_path))
    if np.diff(study.patient).min() == 0:
        raise ValueError("unexpected empty history")
    dest.mkdir(exist_ok=True, parents=True)
    flat = dest / "tokens.bin"
    buf = flat.with_suffix(".partial")
    study.tokens.astype("<u2", copy=False).tofile(buf)
    buf.replace(flat)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(
            f,
            sha=sha,
            split=condition,
            patients=rows,
            days=study.dates,
            tokens=study.ptr,
            notes=study.patient,
        )
    tmp.replace(path)


def export(a, reader, version, i, condition):
    from oci.note_learning.records import Histories

    from .extra_views import encode

    key, rows = records(a.root, i)
    src = a.cache / condition / key
    sha = digest(a.model / "tokenizer.json")
    docs, actual = Histories.load(src, sha, condition)
    np.testing.assert_array_equal(actual, rows)
    name = "history" if condition == "text" else "masked"
    out = a.features / key / (name + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": digest(src / "records.npz"),
        "tokens": digest(src / "tokens.bin"),
        "condition": condition,
        "code": version,
        "reader": PRIMARY,
        "n": N,
        "q": Q,
    }
    check = out.with_suffix(".json")
    if out.exists() and check.exists():
        if json.loads(check.read_text()) != dict(meta, sha=digest(out)):
            raise ValueError("different cached inputs")
        return
    values = encode(reader, docs.subset(np.arange(N)), docs.subset(np.arange(N, N + Q)))
    if values.shape != (N + Q, 128):
        raise ValueError("unexpected representation")
    tmp = out.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, rows=rows, **{name: values})
    tmp.replace(out)
    check.write_text(json.dumps(dict(meta, sha=digest(out)), indent=2, sort_keys=True) + "\n")


def run(a):
    if digest(a.model / "model.json") != PRIMARY:
        raise ValueError("different reader")
    start = time.monotonic()
    if a.mode == "export":
        import torch

        from oci.note_learning import inference

        from . import extra_views

        torch.set_num_threads(1)
        if torch.device(a.device).type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.26)
        version = {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(extra_views.__file__),
                *sorted(Path(inference.__file__).parent.glob("*.py")),
            ]
        }
        reader = inference.load(a.model, device=a.device).reader
    for i in a.indices:
        for c in a.conditions:
            print(CHECK[i], c, "begin", round(time.monotonic() - start, 1), flush=True)
            if a.mode == "tokens":
                read_source(a, i, c)
            else:
                export(a, reader, version, i, c)
            print(CHECK[i], c, a.mode, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["tokens", "export"])
    p.add_argument("indices", nargs="+", type=int, choices=range(len(CHECK)))
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--design", type=Path)
    p.add_argument("--features", type=Path, default=Path("lab/seq_features"))
    p.add_argument("--cache", type=Path, default=Path("lab/check_tokens"))
    p.add_argument("--model", type=Path, default=Path("research_models/learned_history"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
