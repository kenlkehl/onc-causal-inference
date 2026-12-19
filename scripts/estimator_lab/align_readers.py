"""Compare frozen note readers and the separate choice of their coordinates.

One fitting mode reads only historical features and frequency of tokenizer
entries. The other mode uses the recorded treatment and response of unrelated
randomized studies. Neither mode uses scores from the target populations.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.learned_axes import limited, task_orientation
from oci.note_learning.directions import Projection, covariance

from . import orientation_budget, reader_archive
from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .reader_features import save
from .series_fit import partitions

READERS = ("base", "cold", "multi")
KEYS = {"base": "parallel", "cold": "no_trials", "multi": "joint_targets"}


def paths(a, key):
    return a.original if key == "base" else a.home / KEYS[key]


def fit(a):
    start = time.monotonic()
    samples = split(a.root, "auxiliary")
    ids, site, refs, _, _ = partitions(samples)
    reference = np.zeros(len(ids), bool)
    reference[refs] = True
    group = site[~reference]
    source = {
        "tokenizer": digest(a.data / "tokenizer.json"),
        "script": digest(Path(__file__)),
        "orientation": digest(Path(task_orientation.__file__)),
        "mode": a.mode,
        "count": a.rank,
        "readers": {},
    }
    if a.mode == "lexical":
        frequencies = orientation_budget.words(a.data, ids[~reference])
        source["script_for_words"] = digest(Path(orientation_budget.__file__))
        source["moments"] = digest(Path(limited.__file__))
        print(
            "words",
            frequencies.shape,
            frequencies.nnz,
            time.monotonic() - start,
            flush=True,
        )
    else:
        source["panel"] = digest(a.panel)
        assigned, y = trials(a.panel, np.sort(ids), ids)
    systems = {}
    for key in READERS:
        network = paths(a, key) / "best.pt"
        identity = a.archive / (KEYS[key] + ".npz")
        status = json.loads(network.with_suffix(".json").read_text())
        extra = status.get("supplement") or {}
        if key == "cold" and extra:
            raise ValueError("expected a response-free first stage")
        if a.mode == "trial" and source["panel"] in (
            extra.get("trials"),
            status.get("trials"),
        ):
            raise ValueError("need a separate set of randomized studies")
        inputs = reader_archive.identity(samples, a.data, network)
        x = reader_archive.checked(identity, inputs, ids)
        source["readers"][key] = {
            "person_vectors": digest(identity),
            "reader": digest(network),
        }
        prior = limited.History.prepare(x[~reference], group)
        if a.mode == "lexical":
            assoc, scores = limited.associations(prior.z, frequencies, group)
            keep = np.flatnonzero(scores > 0)
            idx = keep[np.argsort(-scores[keep], kind="stable")[:3072]]
            if len(idx) < a.rank:
                raise ValueError("need more reproducible token associations")
            m = assoc[idx]
        else:
            z = np.zeros((len(x), prior.z.shape[1]))
            z[~reference] = prior.z
            m = covariance(z, assigned, y, site, reference)
        systems[key] = (prior.center, prior.scale, m)
        print(key, m.shape, round(time.monotonic() - start, 2), flush=True)
    # Use the first common penalty with all columns active. Outcomes of
    # patients in new studies do not exist in these files.
    maps = {}
    diag = {}
    for penalty in a.penalties:
        for key in READERS:
            maps[key], diag[key] = task_orientation.basis(
                *systems[key], len(group), count=a.rank, penalty=penalty
            )
            print(
                key, penalty, diag[key], round(time.monotonic() - start, 2), flush=True
            )
        if all(d["directions"] == a.rank for d in diag.values()):
            break
    else:
        raise ValueError("the orientation step lost dimensions")
    dest = a.out / a.mode
    dest.mkdir(exist_ok=False, parents=True)
    source["penalties"] = a.penalties
    source["chosen"] = penalty
    source["diagnostics"] = diag
    for key in READERS:
        f = dest / (key + ".npz")
        maps[key].save(f, source["readers"][key]["reader"])
        source["readers"][key]["map"] = digest(f)
    (dest / "summary.json").write_text(
        json.dumps(source, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def export(a):
    directory = a.out / a.mode
    file = directory / "summary.json"
    spec = json.loads(file.read_text())
    if spec["script"] != digest(Path(__file__)) or spec["mode"] != a.mode:
        raise ValueError("changed fitting protocol")
    for name, rows in split(a.root, a.group):
        details = {"summary": digest(file)}
        outputs = {}
        for key in READERS:
            identity = spec["readers"][key]
            frame = paths(a, key) / "values" / a.group / (name + ".npz")
            width = directory / (key + ".npz")
            if digest(width) != identity["map"]:
                raise ValueError("different projections")
            model = Projection.load(width, identity["reader"])
            with np.load(frame, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                expected = (
                    str(f["model"])
                    if key == "base"
                    else json.loads(str(f["identity"]))["reader"]["net"]
                )
                if expected != identity["reader"] or str(f["group"]) != a.group:
                    raise ValueError("incorrect measurements or group")
                z = f["learned_sequence" if key == "base" else "view_latent"]
            outputs["view_" + key + "_" + a.mode] = model.transform(z).astype(
                np.float32
            )
            details[key] = digest(frame)
        save(
            directory / "values" / a.group / (name + ".npz"),
            details,
            rows,
            a.group,
            outputs,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "export"])
    p.add_argument("mode", choices=["lexical", "trial"])
    p.add_argument("out", type=Path)
    p.add_argument("--group", choices=["develop", "indirect"], default="develop")
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--original", type=Path, default=Path("lab/neural/parallel"))
    p.add_argument("--archive", type=Path, default=Path("lab/reader_work/fixed_text"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--panel", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--rank", type=int, default=80)
    p.add_argument(
        "--penalties", type=float, nargs="+", default=[0.23, 0.19, 0.15, 0.12, 0.1]
    )
    args = p.parse_args()
    if args.action == "fit":
        fit(args)
    else:
        export(args)
