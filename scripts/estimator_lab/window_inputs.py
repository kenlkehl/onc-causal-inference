"""Apply historical matching experiments to the same six development populations."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import pairing, study_time, window_evidence
from oci.trajectory_learning.observations import Records

from . import extra_panel, match_read, path_inputs, window_training
from .confirm_models import digest
from .history import DEVELOP
from .pfn_numkm import exact_panel

METHODS = ("complete", *window_evidence.METHODS)


def readers(a):
    names = {k: a.out / "noisy" / k / "tagger.pt" for k in window_evidence.METHODS}
    names.update(
        complete=a.out / "intact" / "exact" / "tagger.pt",
        curves=a.work / "matched" / "tagger.pt",
    )
    out = {}
    descriptor = {}
    baseline = None
    for method, file in names.items():
        model, data = match_read.load(file, a.device)
        check = {
            t: data[t]
            for t in (
                "train",
                "valid",
                "epochs",
                "batch",
                "seed",
                "stride",
                "min_people",
                "tagger",
            )
        }
        check["cohorts"] = {
            k: (z["words"], z["side"]) for k, z in data["sources"].items()
        }
        if baseline is None:
            baseline = check
        if check != baseline or data["tagger"] != digest(Path(pairing.__file__)):
            raise ValueError("expect the same historical examples")
        if method != "curves" and (
            data["script"] != digest(Path(window_training.__file__))
            or data["evidence"] != digest(Path(window_evidence.__file__))
            or data["window"] != vars(window_evidence.Window())
            or data["method"] != ("exact" if method == "complete" else method)
            or data["intervention"]
            != (None if method == "complete" else vars(window_training.Noise()))
        ):
            raise ValueError("different historical protocol")
        threshold = 0.80 if method == "curves" else 0.50
        if method == "sparse":
            threshold = torch.load(file, map_location="cpu", weights_only=True)[
                "threshold"
            ]
            if not (0 < threshold <= 1):
                raise ValueError("invalid threshold from validation set")
        out[method] = (model, threshold)
        descriptor[method] = {
            "sha256": digest(file),
            "threshold": threshold,
            "channels": len(model.channels),
        }
    return out, descriptor, next(iter(data["sources"].values()))["words"]


def convert(tagged, observed_rows, rows, n):
    index = path_inputs.invert(observed_rows, rows)
    f = tagged.records
    data = Records(f.n, f.keys, index[f.row], f.channel, f.day, f.value)
    z, info = study_time.paths(data, n, "curves", tagged.score)
    return z, info


@torch.inference_mode()
def nonnull(model, store, threshold):
    """Select the most likely measurement even when no exact match is most probable."""
    device = next(model.parameters()).device
    scores = []
    for j in range(0, len(store.values), 16384):
        x = torch.as_tensor(store.anchors[j : j + 16384], device=device)
        scores.append(
            torch.stack(model(x).softmax(1)[:, 1:].max(1), dim=1).cpu().numpy()
        )
    s, k = np.vstack(scores).T if scores else np.empty((2, 0), np.float32)
    if not np.isfinite(s).all():
        raise ValueError("invalid confidence")
    keep = np.flatnonzero(s >= threshold)
    row, day, val = pairing.mentions(store)
    data = Records(
        len(store.rows),
        model.channels,
        row[keep].astype(np.int32),
        k[keep].astype(np.int32),
        day[keep],
        val[keep],
    )
    return pairing.Tagged(data, s[keep], keep)


def apply(population, store, rows, readers, n):
    if len(population) != len(rows) or len(store.rows) != len(rows):
        raise ValueError("unaligned people")
    matrices = {}
    decisions = {}
    counts = {}
    for k, (model, threshold) in readers.items():
        predictions = (
            nonnull(model, store, threshold)
            if k == "sparse"
            else pairing.predict(model, store, min_probability=threshold)
        )
        z, info = convert(predictions, store.rows, rows, n)
        matrices[k] = np.column_stack([population, z])
        decisions[k] = predictions.records
        counts[k] = info
    return matrices, decisions, counts


def audit(decisions, observed_rows, original, rows):
    """One score per unique event. Use the same eligible channels for all models."""
    schema = tuple(sorted({c for x in decisions.values() for c in x.keys}))
    truth = match_read.events(original, rows, schema)
    result = {}
    for name, raw in decisions.items():
        pred = match_read.events(raw, observed_rows, schema)
        hit = len(np.intersect1d(truth, pred, assume_unique=True))
        result[name] = {"eligible": len(truth), "reported": len(pred), "correct": hit}
    return result


def run(a):
    begin = monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
    fitted, description, vocabulary = readers(a)
    folder = a.out / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        key = DEVELOP[i]
        name = key + ".npz"
        inputs = a.work / "recorded" / "develop" / name
        ref = a.work / "pathway" / "inputs" / name
        separate = a.series / name
        out = folder / name
        meta = out.with_suffix(".json")
        lock = {
            "models": description,
            "cohort": key,
            "population": digest(inputs),
            "record": digest(separate),
            "reference": digest(ref),
            "script": digest(Path(__file__)),
            "curves": digest(Path(study_time.__file__)),
        }
        if meta.exists():
            old = json.loads(meta.read_text())
            if old["setup"] != lock or digest(out) != old["data"]:
                raise ValueError("changed development protocol")
            continue
        with np.load(inputs, allow_pickle=False) as f:
            rows = f["rows"]
            standard = f["view_large"]
        if standard.shape != (path_inputs.N + 512, 144):
            raise ValueError("wrong history feature matrix")
        store, source = exact_panel(a, key, rows)
        if any(
            source[k] != vocabulary[k] for k in ("codec", "encoder", "vocab", "code")
        ):
            raise ValueError("different historical backbone")
        matrices, decisions, counts = apply(
            standard, store, rows, fitted, path_inputs.N
        )
        cached_rows = store.rows
        del store
        with np.load(ref, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            np.testing.assert_allclose(
                matrices["curves"][:, 144:],
                f["view_temporal"],
                rtol=1.0e-4,
                atol=1.0e-5,
                equal_nan=True,
            )
        tmp = out.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.savez(handle, rows=rows, **{k: matrices[k] for k in METHODS})
        tmp.replace(out)
        # Only the separate scoring operation receives dated structured readings.
        check = audit(decisions, cached_rows, Records.load(separate, rows), rows)
        extra_panel.put(
            meta, {"setup": lock, "info": counts, "check": check, "data": digest(out)}
        )
        print(
            key,
            {k: v["channels"] for k, v in counts.items()},
            round(monotonic() - begin, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--block", type=int, default=64)
    p.set_defaults(group="develop")
    run(p.parse_args())
