"""Reusable factual predictions for public, development studies only.

No target arrays are stored. The scorer recreates the synthetic examples and checks
a hash before computing errors. Do not call this module on sealed benchmarks.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.experts import Predictions, predict_all
from oci.estimator_lab.network import channel_weights, combine, load

from .development import designs, panel
from .metrics import fingerprint, score
from .public import examples


def strategy(broad):
    if broad:
        from oci.estimator_lab.adaptive import NAMES as names
        from oci.estimator_lab.adaptive import candidates as method

        from .broad_factual import fingerprint as digest
    else:
        from oci.estimator_lab.experts import NAMES as names
        from oci.estimator_lab.experts import predict_all as method

        from .factual import fingerprint as digest
    return names, method, digest()


def studies(name, i):
    if name in ("small", "hard", "wide"):
        for spec in designs(i, name):
            yield from panel(**spec)
    elif name == "mixed":
        from .mixed_panel import studies as mixed

        yield from mixed(i)
    elif name == "within":
        from .weighted_panel import studies as within

        yield from within(i, method="within")
    elif name == "weighted":
        from .weighted_panel import studies as weighted

        yield from weighted(i)
    elif name == "augmented":
        from .mixed_panel import augmented

        yield from augmented(i)
    elif name == "dose":
        from .dose import studies as nested_context

        yield from nested_context(i)
    elif name == "dense500":
        from .dense500 import studies as wide_vectors

        yield from wide_vectors(i)
    elif name == "serial":
        from .assay_panel import studies as serial

        yield from serial(i)
    elif name == "lexical":
        from .lexical_panel import studies as additional

        yield from additional(i)
    elif name == "remainder":
        from .remainder_panel import studies as remainder

        yield from remainder(i)
    elif name == "clean":
        from .clean_panel import studies as clean

        yield from clean(i)
    elif name == "fused":
        from .clean_panel import studies as clean

        yield from clean(
            i,
            views=(
                "standard+pairs+visits",
                "fused_logcosh+pairs+visits",
                "fused_logcosh+pairs+visits+table",
            ),
        )
    elif name == "ablation":
        from .reader_ablation import studies as ablated

        yield from ablated(i)
    elif name == "hints":
        from .hints_panel import studies as clues

        yield from clues(i)
    elif name == "trajectory":
        from .trajectory_panel import studies as series

        yield from series(i)
    elif name == "cancel":
        from .challenge import nuisance

        yield from nuisance(i)
    elif name == "dialog":
        from .paraphrase_panel import rewritten

        yield from rewritten(
            i,
            views=("denoise64+wide", "denoise64+set", "denoise64+bigset", "denoise64+graph"),
            extras={
                "biggerZ": {"direction_24_34": "wide"},
                "sg1": {"set24_t56_m55": "set"},
                "sg8": {"set24_t56_m55": "bigset"},
                "d3": {"d24_t50_m50": "graph"},
            },
        )
    elif name == "rewritten":
        from .paraphrase_panel import rewritten

        yield from rewritten(i)
    elif name == "novel":
        from .novelty import studies as assess

        yield from assess(
            i,
            (
                "denoise64_words_logcosh",
                "denoise64_words_logcosh+phrase_contrast_24",
                "denoise64_words_logcosh+phrase_contrast_24+table",
                "table",
                "recorded",
            ),
        )
    elif name.startswith("notes_"):
        from .notes_panel import studies as records

        yield from records(name, i)
    else:
        yield from examples(name, i)


def predictions(ex, out, triples, digest, method=predict_all):
    # Store each study separately for interruption recovery.
    key = fingerprint(ex)
    file = out / (key + ".npz")
    if not file.exists():
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            bank = method(ex.study, triples=triples)
        import os

        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                features=bank.features,
                anchors=bank.anchors.mean(axis=0, keepdims=True),
                output=bank.output,
                scanned=bank.scanned,
                support=bank.support,
                sha=key,
                implementation=digest,
                triples=triples,
            )
        tmp.replace(file)
    with np.load(file, allow_pickle=False) as z:
        if (
            str(z["implementation"]) != digest
            or str(z["sha"]) != key
            or int(z["triples"]) != triples
        ):
            raise ValueError("cached studies or estimator changed")
        return Predictions(
            z["features"], z["output"], z["anchors"], tuple(z["support"]), tuple(z["scanned"])
        )


def run(bankdir, name, part, parts, blocks, triples=84, broad=False, only=None):
    start = time.monotonic()
    _, method, digest = strategy(broad)
    for i in np.random.default_rng(58188).permutation(blocks)[part::parts]:
        folder = bankdir / name / str(i)
        folder.mkdir(exist_ok=True, parents=True)
        for j, ex in enumerate(studies(name, int(i))):
            if only and (ex.labels["ot"], ex.labels["law"]) != tuple(only):
                continue
            predictions(ex, folder, triples, digest, method)
            if (j + 1) % 12 == 0:
                print(name, i, j + 1, round(time.monotonic() - start, 2), flush=True)
        print("done", name, i, round(time.monotonic() - start, 2), flush=True)


def report(bankdir, name, blocks, triples, out, paths, broad=False):
    networks = {Path(path).stem: load(path) for path in paths}
    names, method, digest = strategy(broad)
    if (
        len(networks) != len(paths)
        or set(networks).intersection(names)
        or any(
            str(model["digest"]) != digest or tuple(model["names"]) != names
            for model in networks.values()
        )
    ):
        raise ValueError("duplicate, incompatible or stale weights")
    out.mkdir(exist_ok=True, parents=True)
    for i in range(blocks):
        folder = bankdir / name / str(i)
        file = out / f"block_{i}.jsonl"
        if file.exists():
            raise FileExistsError(file)
        tmp = file.with_suffix(".tmp")
        with tmp.open("w") as f:
            for ex in studies(name, i):
                if not (folder / (fingerprint(ex) + ".npz")).exists():
                    raise ValueError("missing study")
                bank = predictions(ex, folder, triples, digest, method)
                w = {k: channel_weights(bank.features, model) for k, model in networks.items()}
                outputs = {k: combine(ex.study, bank, wt) for k, wt in w.items()}
                outputs.update({k: bank.output[:, :, b] for b, k in enumerate(names)})
                result = {k: score(pred, ex) for k, pred in outputs.items()}
                row = {
                    "labels": ex.labels,
                    "sha": fingerprint(ex),
                    "scores": result,
                    "supported": bool(all(bank.support)),
                    "weights": {k: wt.tolist() for k, wt in w.items()},
                }
                f.write(json.dumps(row, allow_nan=False, default=lambda x: x.item()) + "\n")
        tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--root", type=Path)
    p.add_argument("--broad", action="store_true")
    p.add_argument("--panel", default="clinical")
    p.add_argument("--out", type=Path)
    p.add_argument("--triples", type=int, default=84)
    p.add_argument("--weights", nargs="*", default=[])
    p.add_argument("--only", nargs=2, metavar=("OUTCOME", "LAW"))
    a = p.parse_args()
    if a.root is None:
        a.root = Path("lab/banks2" if a.broad else "lab/banks")
    if a.part is None:
        if a.only:
            p.error("--only applies to generation")
        if a.out is None:
            p.error("provide output directory")
        report(a.root, a.panel, a.blocks, a.triples, a.out, a.weights, a.broad)
    else:
        run(a.root, a.panel, a.part, a.parts, a.blocks, a.triples, a.broad, a.only)
