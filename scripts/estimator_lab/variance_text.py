"""Clinical test of historical population variation as a source of coordinates.

This applies to unsealed synthetic histories only. Mapping takes place
before simulating any treatment study on these patients.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.representation_lab import variance_axes as axes

from . import patient_axes as source
from . import reader_archive, scramble_axes
from .confirm_models import digest
from .extra_panel import put
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people
from .series_fit import partitions

# Semi-synthetic reference is a fixed rotation of the previously chosen 80.
# The other two representations enter as raw 128-dimensional states.
CHOICES = {
    "rotated": (("site", 0.0, False), ("partial", 0.15, False), ("shuffle", 0.0, True)),
    "full": (("hidden", 0.15, False),),
    "unlabeled": (("none", 0.15, False),),
}


def version():
    return {
        f.name + "@" + f.parent.name: digest(f)
        for f in (
            Path(__file__),
            Path(axes.__file__),
            Path(source.__file__),
            Path(reader_archive.__file__),
            Path(scramble_axes.__file__),
        )
    }


def prepare(a):
    start = time.monotonic()
    historical = split(a.root, "auxiliary")
    ids, site, _ref, train, check = partitions(historical)
    sign = version()
    status = {
        "code": sign,
        "historical_ids": people(ids),
        "n_train": len(train),
        "n_check": len(check),
        "environments": len(np.unique(site)),
        "fits": {},
    }
    a.out.mkdir(exist_ok=False, parents=True)
    for key, choices in CHOICES.items():
        network = source.reader(a, key) / "best.pt"
        file = a.archive / (source.SOURCES[key] + ".npz")
        initial = reader_archive.checked(
            file, reader_archive.identity(historical, a.data, network), ids
        )
        if key == "unlabeled":
            record = json.loads(network.with_suffix(".json").read_text())
            if record.get("trials") or record.get("supplement"):
                raise ValueError("unlabeled control had historical responses")
        raw, info = source.rotate(a, key, digest(network), initial)
        for label, ridge, shuffled in choices:
            model, log = axes.fit(
                raw[train], site[train], width=80, ridge=ridge, shuffled=shuffled
            )
            diag = model.check(raw[check], site[check])
            output = a.out / (label + ".npz")
            with output.open("xb") as fp:
                np.savez(
                    fp, center=model.center, initial=model.initial, basis=model.basis
                )
            report = {
                "trained": digest(file),
                "map": digest(output),
                "kind": key,
                "prior": info,
                "checkpoint": digest(network),
                "score": log,
                "validation": diag,
                "ridge": ridge,
                "shuffled": shuffled,
            }
            status["fits"][label] = report
            print(
                key,
                label,
                round(log[0], 3),
                round(log[-1], 3),
                round(diag["before"], 3),
                round(diag["after"], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    put(a.out / "study.json", status)
    apply(a)


def apply(a):
    file = a.out / "study.json"
    status = json.loads(file.read_text())
    if status["code"] != version():
        raise ValueError("different transformation")
    train = np.concatenate([idx for _, idx in split(a.root, "auxiliary")])
    if people(train) != status["historical_ids"]:
        raise ValueError("different historical patients")
    for name, rows in split(a.root, "develop"):
        if np.intersect1d(rows, train).size:
            raise ValueError("overlap with historical records")
        data = {}
        meta = {"fit": digest(file)}
        for key, choices in CHOICES.items():
            path = source.reader(a, key) / "values" / "develop" / (name + ".npz")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                model_id = (
                    str(f["model"])
                    if key != "unlabeled"
                    else json.loads(str(f["identity"]))["reader"]["net"]
                )
                if str(f["group"]) != "develop":
                    raise ValueError("unexpected patients")
                raw, info = source.rotate(a, key, model_id, f[source.VECTORS[key]])
            if key == "rotated":
                with np.load(
                    a.home / "rotation/develop" / (name + ".npz"), allow_pickle=False
                ) as f:
                    np.testing.assert_array_equal(f["rows"], rows)
                    np.testing.assert_allclose(
                        f["view_rotate1"], raw, rtol=5.0e-6, atol=5.0e-6
                    )
            meta[key] = digest(path)
            for label, _ridge, _shuffled in choices:
                details = status["fits"][label]
                output = a.out / (label + ".npz")
                if (
                    details["map"] != digest(output)
                    or details["checkpoint"] != model_id
                    or details["prior"] != info
                    or details["kind"] != key
                ):
                    raise ValueError("different reader or basis")
                with np.load(output, allow_pickle=False) as w:
                    model = axes.Axes(**{k: w[k] for k in w.files})
                data["view_env_" + label] = model.transform(raw).astype(np.float32)
        save(
            a.out / "values" / "develop" / (name + ".npz"), meta, rows, "develop", data
        )
        print(name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--original", type=Path, default=Path("lab/neural/parallel"))
    p.add_argument("--basis", type=Path, default=Path("lab/neural/dirPaired"))
    p.add_argument("--archive", type=Path, default=Path("lab/reader_work/fixed_text"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    args = p.parse_args()
    if args.apply:
        apply(args)
    else:
        prepare(args)
