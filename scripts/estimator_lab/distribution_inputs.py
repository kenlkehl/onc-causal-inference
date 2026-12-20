"""Use a shared set of historical type labels for all four temporal readers."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import distribution_history as history
from oci.representation_lab import pairing, random_curves, streams
from oci.trajectory_learning.observations import Records

from . import (
    lagged_inputs,
    match_read,
    transport_curves,
    transport_numbers,
    transport_records,
)
from .confirm_models import digest
from .extra_panel import put

FEATURES = ("text_raw", "text_clean", "both_raw", "both_clean")


def parent(a):
    old = copy.copy(a)
    old.out = a.previous
    return old


def code():
    return {
        **lagged_inputs.code(),
        **{
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(history.__file__),
                Path(lagged_inputs.__file__),
            )
        },
    }


def checked(a, i, site, info):
    location = a.out / "features" / str(i)
    path = location.with_suffix(".npz")
    meta = json.loads(location.with_suffix(".json").read_text())
    previous, old = lagged_inputs.checked(parent(a), i, site, info)
    if meta != {
        "profile": site.profile(),
        "input": old["features"],
        "features": digest(path),
        "code": code(),
    }:
        raise ValueError("different prepared study")
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"rows", *FEATURES}:
            raise ValueError("unexpected comparison")
        np.testing.assert_array_equal(site.rows, f["rows"])
        values = {k: f[k] for k in FEATURES}
    for name, x in values.items():
        base = previous["text" if name.startswith("text") else "recorded"]
        if not np.array_equal(np.isnan(base), np.isnan(x)) or np.isinf(x).any():
            raise ValueError("changed coverage")
        np.testing.assert_allclose(
            x[:, 3::4], base[:, 3::4], equal_nan=True, atol=1.0e-12, rtol=1.0e-12
        )
    return values, meta


def reprocess(obs, n, expected, confidence=None):
    original, keys = random_curves.features(obs, n, confidence)
    np.testing.assert_allclose(
        original, expected, equal_nan=True, rtol=1.0e-4, atol=1.0e-5
    )
    return history.features(obs, n, keys, confidence)


def prepare(a, i, site, net, version):
    old, info = transport_curves.checked(a.source / "features", i, site, a.home)
    _, prev = lagged_inputs.checked(parent(a), i, site, info)
    marker = a.out / "features" / f"{i}.json"
    if (
        info["models"]["tagger"] != version
        or info["threshold"] != 0.80
        or not all(lagged_inputs.code().get(k) == v for k, v in info["code"].items())
    ):
        raise ValueError("historical reader mismatch")
    if not marker.exists():
        cache, meta = transport_numbers.inputs(a, i, site.rows)
        if meta != info["input"]:
            raise ValueError("different texts")
        buf = streams.Store.concatenate(
            list(streams.read_shards(cache, site.rows, "transport", block=64))
        )
        np.testing.assert_array_equal(buf.rows, site.rows)
        tagged = pairing.predict(net, buf, min_probability=info["threshold"])
        del buf
        text = reprocess(tagged.records, site.n, old["text"], tagged.score)
        direct = Records.load(a.home / "data" / str(i) / "numeric.npz", site.rows)
        both = reprocess(direct, site.n, old["recorded"])
        temp = marker.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez(
                f, rows=site.rows, **dict(zip(FEATURES, (*text, *both), strict=True))
            )
        path = marker.with_suffix(".npz")
        temp.replace(path)
        put(
            marker,
            {
                "profile": site.profile(),
                "input": prev["features"],
                "code": code(),
                "features": digest(path),
            },
        )
    return checked(a, i, site, info)


def options(p):
    p.add_argument("out", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path("lab/reader_work/transport_paths")
    )
    p.add_argument("--previous", type=Path, default=Path("lab/reader_work/lagged"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")


def main(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.09)
    (a.out / "features").mkdir(parents=True, exist_ok=True)
    model = a.work / "matched/tagger.pt"
    net, _ = match_read.load(model, a.device)
    start = time.monotonic()
    sites = transport_records.populations(a.root)
    for i in a.indices:
        values, _ = prepare(a, i, sites[i], net, digest(model))
        print(
            i,
            sites[i].family,
            values["text_raw"].shape,
            values["both_raw"].shape,
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    options(p)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--indices", nargs="+", type=int, choices=range(6), default=list(range(6))
    )
    main(p.parse_args())
