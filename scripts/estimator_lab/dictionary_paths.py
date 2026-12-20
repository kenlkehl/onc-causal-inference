"""Learn a compact measurement dictionary from pre-index trajectories.

The output stage does not read paired measurements. Optional type decoding is
a separate call run only after creation of the new features.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import amount_identity, pairing, path_dictionary
from oci.trajectory_learning.observations import Records

from . import amount_read, path_inputs
from .confirm_models import digest
from .history import DEVELOP
from .pfn_numkm import exact_panel
from .reader_eval import write

N = path_inputs.N


def prototypes(centers):
    # Only the final, square-root probability part of each matched center.
    arr = centers["joint"][:, 384:].detach().cpu().numpy().astype(float)
    mass = arr**2
    if not (mass.sum(1) > 0).all():
        raise ValueError("invalid density centers")
    return mass / mass.sum(1, keepdims=True)


def features(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    origin = a.work / "discovered"
    net, centers, info = amount_read.load(origin, a.device)
    probabilities = prototypes(centers)
    folder = a.out / "values/develop"
    folder.mkdir(parents=True, exist_ok=True)
    (a.out / "events").mkdir(exist_ok=True)
    for i in a.indices:
        key = DEVELOP[i]
        saved = origin / "values/develop" / (key + ".npz")
        with np.load(saved, allow_pickle=False) as f:
            rows = f["rows"]
            prior = json.loads(str(f["identity"]))
        if len(rows) != N + 512 or prior["reader"] != digest(origin / "model.pt"):
            raise ValueError("wrong study")
        spec = {
            "reader": prior["reader"],
            "initial": digest(saved),
            "version": digest(Path(path_dictionary.__file__)),
            "code": digest(Path(__file__)),
        }
        output = folder / (key + ".npz")
        event = a.out / "events" / (key + ".npz")
        if event.exists():
            with np.load(event, allow_pickle=False) as f:
                if spec != json.loads(str(f["identity"])):
                    raise ValueError("event provenance changed")
            rec = Records.load(event, rows)
        else:
            store, source = exact_panel(a, key, rows)
            if source != prior["input"]:
                raise ValueError("unmatched note cache")
            indices = amount_identity.infer(net, centers, store.anchors)["joint"]
            rec = amount_read.as_series(store, rows, indices, info["slots"])
            del store, indices
            tmp = event.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    patients=rows,
                    keys=np.array(rec.keys, dtype=str),
                    row=rec.row,
                    day=rec.day,
                    channel=rec.channel,
                    value=rec.value,
                    source=spec["reader"],
                    identity=json.dumps(spec, sort_keys=True),
                )
            tmp.replace(event)
        print("read", key, len(rec.row), round(time.monotonic() - start, 1), flush=True)
        x, assign, summary = path_dictionary.compress(rec, probabilities, N)
        if output.exists():
            with np.load(output, allow_pickle=False) as f:
                if spec != json.loads(str(f["identity"])):
                    raise ValueError("feature calculation changed")
                np.testing.assert_array_equal(f["rows"], rows)
                np.testing.assert_array_equal(f["assignment"], assign)
                np.testing.assert_allclose(f["view_cut"], x, atol=1.0e-9)
        else:
            tmp = output.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    rows=rows,
                    view_cut=x,
                    group="develop",
                    assignment=assign,
                    identity=json.dumps(spec, sort_keys=True),
                    summary=json.dumps(summary, sort_keys=True),
                )
            tmp.replace(output)
        print("done", key, summary, round(time.monotonic() - start, 1), flush=True)


def check(a):
    from types import SimpleNamespace

    codes = torch.load(
        a.work / "matched/tagger.pt", map_location="cpu", weights_only=True
    )["labels"]
    for i in a.indices:
        key = DEVELOP[i]
        path = a.out / "values/develop" / (key + ".npz")
        with np.load(path, allow_pickle=False) as f:
            rows = f["rows"]
            assign = f["assignment"]
            summary = json.loads(str(f["summary"]))
            signature = str(f["identity"])
        event = a.out / "events" / (key + ".npz")
        with np.load(event, allow_pickle=False) as f:
            if signature != str(f["identity"]):
                raise ValueError("mismatched observations")
        records = Records.load(event, rows)
        # Convert each mention to a single event in the stored patient order.
        if np.any(np.diff(records.row) < 0):
            ix = np.argsort(records.row, kind="stable")
            records = Records(
                records.n,
                records.keys,
                records.row[ix],
                records.channel[ix],
                records.day[ix],
                records.value[ix],
            )
        table = SimpleNamespace(
            rows=rows,
            days=records.day,
            values=records.value,
            patient=np.r_[0, np.cumsum(np.bincount(records.row, minlength=len(rows)))],
            mention_ptr=np.arange(len(records.row) + 1),
        )
        truth = Records.load(a.series / (key + ".npz"), rows)
        flags = pairing.match(table, truth, rows, codes)
        ix = assign[records.channel]
        eligible = ix >= 0
        names = tuple(f"merged{j}" for j in range(summary["selected"]))
        obs = Records(
            records.n,
            names,
            records.row[eligible],
            ix[eligible],
            records.day[eligible],
            records.value[eligible],
        )
        diagnostic = amount_read.diagnostic(obs, N, flags[eligible], names)
        cross = amount_read.diagnostic(records, N, flags, records.keys)
        original = json.loads(
            (a.work / "discovered/values/develop" / (key + ".json")).read_text()
        )["joint"]
        for col in ("tested", "correct", "occupied", "mixed", "mentions"):
            if original[col] != cross[col]:
                raise ValueError("inconsistent initial dictionary")
        stats = {
            "cohort": key,
            "types": diagnostic,
            "curve": summary,
            "matched": cross["tested"],
        }
        write(path.with_suffix(".json"), stats)
        print(
            key,
            summary["selected"],
            diagnostic["correct"],
            diagnostic["tested"],
            cross["tested"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", action="store_true")
    p.set_defaults(group="develop")
    args = p.parse_args()
    if args.check:
        check(args)
    else:
        features(args)
