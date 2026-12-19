"""Apply a tagger trained by cross-record coincidence to text alone.

Optional checks against paired measurements are separate from extraction.
These checks require a development panel. They cannot be enabled when
preparing a reserved evaluation.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import pairing
from oci.trajectory_learning import inference
from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .pfn_numkm import align, exact_panel
from .raw_histories import split
from .reader_holdout import select
from .transport_features import SHA, encode_numeric


def load(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = pairing.Tagger(state["labels"], state["width"])
    net.load_state_dict(state["state"])
    return net.to(device).eval(), state["meta"]


def encode(net, temporal, store, rows, threshold):
    order = align(store.rows, rows)
    data = pairing.predict(net, store, min_probability=threshold)
    level, slope, count = pairing.summarize(data)
    series = encode_numeric(temporal, data.records)
    # The number and order of columns remain identical across cohorts.
    features = {
        "view_readings": level[order],
        "view_changes": slope[order],
        "view_counts": count[order],
        "view_implied": series[order],
    }
    return features, data


def events(ref, people, keys):
    """Unique exact event ids for measuring transfer, never used to predict."""
    lookup = {k: i for i, k in enumerate(keys)}
    ix = np.array([lookup.get(k, -1) for k in ref.keys], dtype=np.int32)[ref.channel]
    take = ix >= 0
    out = np.zeros(
        take.sum(),
        dtype=[
            ("channel", "<i4"),
            ("patient", "<i8"),
            ("day", "<f4"),
            ("value", "<f4"),
        ],
    )
    out["channel"] = ix[take]
    out["patient"] = people[ref.row[take]]
    out["day"] = ref.day[take]
    out["value"] = ref.value[take]
    return np.unique(out)


def audit(tagged, rows, ref, people):
    """Did the implied value occur in a separately stored electronic record?"""
    align(rows, people)
    keys = tagged.records.keys
    first = events(tagged.records, rows, keys)
    second = events(ref, people, keys)
    both = np.intersect1d(first, second, assume_unique=True)
    counts = [
        np.bincount(x["channel"], minlength=len(keys)) for x in (first, second, both)
    ]
    return [
        {"key": k, "predicted": int(n), "observed": int(m), "intersection": int(common)}
        for k, n, m, common in zip(keys, *counts, strict=True)
    ]


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    if a.audit and a.group != "develop":
        raise ValueError("paired observations are excluded from reserved evaluation")
    file = a.out / "tagger.pt"
    net, meta = load(file, a.device)
    template = next(iter(meta["sources"].values()))["words"]
    if digest(a.temporal / "model.json") != SHA["numeric"]:
        raise ValueError("unexpected temporal reader")
    temporal = inference.load(a.temporal, device=a.device)
    if a.group == "extra":
        groups = select(a.root)
        a.raw = a.extra
    else:
        groups = split(a.root, a.group)
    directory = a.out / "values" / a.group
    directory.mkdir(parents=True, exist_ok=True)
    for index in a.indices:
        if index < 0 or index >= len(groups):
            raise ValueError("invalid group")
        key, rows = groups[index]
        store, source = exact_panel(a, key, rows)
        if any(
            source[k] != template[k]
            for k in ("encoder", "vocab", "codec", "code", "block")
        ):
            raise ValueError("changed source")
        identity = json.dumps(
            {
                "input": source,
                "model": digest(file),
                "temporal": SHA["numeric"],
                "threshold": a.threshold,
                "code": digest(Path(__file__)),
                "tagger": digest(Path(pairing.__file__)),
            },
            sort_keys=True,
        )
        measurements, tags = encode(net, temporal, store, rows, a.threshold)
        path = directory / (key + ".npz")
        if path.exists():
            with np.load(path) as f:
                if str(f["identity"]) != identity:
                    raise ValueError("changed measurement model")
                np.testing.assert_array_equal(f["rows"], rows)
                for k, x in measurements.items():
                    np.testing.assert_allclose(
                        x, f[k], rtol=1e-4, atol=1.0e-5, equal_nan=True
                    )
        else:
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, rows=rows, identity=identity, group=a.group, **measurements)
            tmp.replace(path)
        print(
            key,
            round(time.monotonic() - start, 2),
            len(store.values),
            len(tags.score),
            len(np.unique(tags.records.channel)),
            flush=True,
        )
        if a.audit:
            ref = Records.load(a.series / (key + ".npz"), rows)
            scores = audit(tags, store.rows, ref, rows)
            path.with_suffix(".json").write_text(json.dumps(scores, indent=2) + "\n")
            pred, actual, hit = [
                sum(v[k] for v in scores)
                for k in ("predicted", "observed", "intersection")
            ]
            print(
                key,
                pred,
                actual,
                hit,
                round(hit / max(1, pred), 4),
                round(hit / max(1, actual), 4),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--temporal", type=Path, default=Path("research_models/learned_series")
    )
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument(
        "--group", choices=["develop", "extra", "indirect"], default="develop"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--audit", action="store_true")
    run(p.parse_args())
