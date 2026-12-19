"""Can an entire history reveal which subwords belong together?

Apply one unsupervised encoder per development cohort. New patients are
only transformed after fitting and never choose a tokenizer or a basis.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.note_learning import cohort, segments
from oci.note_learning.records import Histories

from .raw_histories import read_tokenizer, split


def rows(a, i, group):
    key, order = split(a.root, group)[i]
    token_file = a.data / "tokenizer.json"
    digest = hashlib.sha256(token_file.read_bytes()).hexdigest()
    vocab = read_tokenizer(token_file).get_vocab_size()
    data, ids = Histories.load(a.data / group / key, digest, group)
    idx = np.argsort(ids)
    pos = idx[np.searchsorted(ids[idx], order)]
    np.testing.assert_array_equal(ids[pos], order)
    if len(set(order)) != len(order) or len(order) != 4608:
        raise ValueError("unrecognized cohort")
    return key, data, pos, order, digest, vocab


BACKGROUND = ("bile_duct_q01", "bile_duct_q03", "bile_duct_q04", "colon_q01")


def background(a, digest, read):
    rng = np.random.default_rng(2318)
    names = dict(split(a.root, "auxiliary"))
    rows = []
    for key in BACKGROUND:
        data, ids = Histories.load(a.data / "auxiliary" / key, digest, "auxiliary")
        np.testing.assert_array_equal(np.sort(ids), np.sort(names[key]))
        sel = rng.permutation(data.n)[:512]
        rows.append(read(data.subset(sel)))
    return np.vstack(rows)


def run(a):
    import torch

    torch.set_num_threads(1)
    for group in a.groups:
        out = a.out / group
        out.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            start = time.monotonic()
            key, data, pos, order, digest, vocab = rows(a, i, group)

            def log(step, value, key=key, start=start):
                print(key, step, round(value, 4), round(time.monotonic() - start, 1), flush=True)

            conf = {
                "seed": a.seed,
                "steps": a.steps,
                "device": a.device,
                "width": a.width,
                "floor": a.floor,
            }
            code = (
                Path(cohort.__file__).read_bytes()
                + Path(segments.__file__).read_bytes()
                + Path(__file__).read_bytes()
                + str((a.background, a.segments)).encode()
            )
            version = hashlib.sha256(
                code + digest.encode() + json.dumps(conf, sort_keys=True).encode()
            ).hexdigest()
            file = out / f"{key}.npz"
            if file.exists():
                with np.load(file) as f:
                    np.testing.assert_array_equal(f["rows"], order)
                    if str(f["model"]) != version:
                        raise ValueError("changed experiment")
                continue
            train = data.subset(pos[:4096])
            if a.segments:
                print("fit vocabulary", group, key, flush=True)
                parser = segments.Segments.fit(train, vocab)
                read = parser.transform
            else:

                def read(h, vocab=vocab):
                    return cohort.counts(h, vocab)

            counts = read(train)
            ref = background(a, digest, read) if a.background else None
            print(group, key, vocab, len(counts), flush=True)
            model = cohort.fit(counts, **conf, background=ref, log=log)
            context = model.predict(counts)
            test = data.subset(pos[4096:])
            query = model.predict(read(test))
            temp = file.with_suffix(".tmp")
            with temp.open("wb") as handle:
                np.savez(
                    handle,
                    group=group,
                    rows=order,
                    model=version,
                    learned_denoised=np.vstack([context[0], query[0]]),
                    learned_components=np.vstack([context[1], query[1]]),
                )
            temp.replace(file)
            print("done", group, key, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2766)
    p.add_argument("--floor", type=float, default=0.10)
    p.add_argument("--background", action="store_true")
    p.add_argument("--segments", action="store_true")
    run(p.parse_args())
