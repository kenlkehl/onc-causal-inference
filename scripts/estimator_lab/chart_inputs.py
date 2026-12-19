"""Apply an exported reader to actual note strings on the reserved split.

No outcome, assignment or documented measurement file is opened here. The
clinical identifiers are only for alignment, split control and reproducible
subsampling. Do not version the resulting patient matrices.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator

from .chart_check import N, records, rng
from .coverage import remove_summary
from .text_inputs import read_records

# Fixed Qwen3-Embedding-0.6B snapshot used in the predeclared comparison.
LANGUAGE = {
    "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "model.safetensors": "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def language_settings(a):
    files = {}
    for name in LANGUAGE:
        with (a.encoder / name).open("rb") as f:
            files[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return {"sha256": files, "batch": a.batch, "threshold": a.threshold, "expanded": a.expanded}


DEFAULT_LANGUAGE = {"sha256": LANGUAGE, "batch": 96, "threshold": 0.34, "expanded": False}


def load_notes(root, corpus, i, short=False, *, remove_from=None):
    key, ids = records(root, i)
    lookup = json.loads((root / "train" / "patient_ids.json").read_text())
    notes = {}
    if remove_from is not None:
        from .residual_notes import phrases, scrub

        if short:
            raise ValueError("use separate stress tests")
        terms = phrases(
            json.loads((remove_from / key / "cohort.json").read_text())["disease_features"]
        )
    for j, group in read_records(corpus, key, lookup, ids):
        if remove_from is None:
            items = remove_summary(group)
        else:
            items = scrub(group, terms)[0]
        if short:
            order = rng(i, 5153, j).permutation(len(items))
            items = [items[q] for q in np.sort(order[: max(1, round(len(order) / 4))])]
        notes[j] = items
    return key, ids, [notes[j] for j in ids]


def encode(model, histories, name):
    ctx, qry, stats = model.reader.read(histories[:N], histories[N:])
    x = np.vstack([ctx, qry])
    neural = stats["neural_columns"]
    out = {name: x}
    if name == "text":
        out["neural"] = x[:, :neural]
    if name == "indirect":
        # The neutral representation occupies the initial columns. Using
        # the same pass keeps its values identical in the paired estimate.
        c = stats["factor_columns"]
        if c <= 0 or c >= x.shape[1]:
            raise ValueError("missing supplemental coordinates")
        out["adapted"] = x
        out["indirect"] = x[:, :-c]
    return out, stats


def build(a):
    if a.device.startswith("cuda"):
        import torch

        torch.cuda.set_per_process_memory_fraction(0.18)
    model = Estimator.load(a.bundle, device="cpu")
    digest = hashlib.sha256((a.bundle / "model.json").read_bytes()).hexdigest()
    language = language_settings(a) if a.encoder else None
    if any(i >= 0 for i in a.groups) and a.encoder and language != DEFAULT_LANGUAGE:
        raise ValueError("unregistered language settings")
    if a.encoder:
        model = model.with_language_model(
            a.encoder, device=a.device, batch=a.batch, threshold=a.threshold, expanded=a.expanded
        )
    if a.auxiliary:
        if a.short or a.encoder or a.label:
            raise ValueError("unexpected supplemental reader settings")
        model = model.with_local_vocabulary()
    if any(i >= 0 for i in a.groups) and (a.label or a.check or (a.short and a.encoder)):
        raise ValueError("use registered names and one observation condition")
    for i in a.groups:
        start = time.monotonic()
        if i >= 0 and not a.frozen:
            raise ValueError("use a negative index for software tests")
        if i >= 0 and digest != a.frozen:
            raise ValueError("expected the frozen bundle")
        key, ids, histories = load_notes(
            a.root,
            a.corpus,
            i,
            short=a.short,
            remove_from=a.design if a.auxiliary == "indirect" else None,
        )
        out = a.out / key
        out.mkdir(parents=True, exist_ok=True)
        label = (
            a.auxiliary
            or a.label
            or ("semantic" if a.encoder else ("short" if a.short else "text"))
        )
        file = out / (label + ".npz")
        if file.exists():
            raise FileExistsError(file)
        print(key, len(histories), label, "read", round(time.monotonic() - start, 1), flush=True)
        data, stats = encode(model, histories, label)
        if a.check:
            if i >= 0:
                raise ValueError("dry run only")
            once = model.reader.read(histories[:N], histories[N : N + 1])
            original = data.get("adapted", data[label])
            gap = np.nanmax(abs(original[N] - once[1][0]))
            print(key, "singleton maximum difference", gap, flush=True)
            np.testing.assert_allclose(once[0], original[:N], atol=1.0e-6)
            np.testing.assert_allclose(
                once[1][0], original[N], atol=2.0e-5 if a.auxiliary else 1e-6
            )
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, rows=ids, **data)
        tmp.replace(file)
        info = {
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "bundle_sha256": digest,
            "stats": stats,
            "mode": label,
            "auxiliary": a.auxiliary,
            "short": a.short,
            "language_model": bool(a.encoder),
            "language_settings": language,
            "expanded": a.expanded,
            "threshold": a.threshold,
        }
        file.with_suffix(".json").write_text(json.dumps(info, sort_keys=True) + "\n")
        print(key, label, stats, round(time.monotonic() - start, 1), flush=True)
        del histories


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("groups", type=int, nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/confirm_features"))
    p.add_argument("--encoder", type=Path)
    p.add_argument("--threshold", type=float, default=0.34)
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--auxiliary", choices=("vocabulary", "indirect"))
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    p.add_argument("--label")
    p.add_argument("--short", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--frozen")
    build(p.parse_args())
