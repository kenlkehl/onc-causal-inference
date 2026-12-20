"""Lock measurement types and apply the same unlabeled compressor across sites.

Only pre-index records, fitted reader files and patient identifiers are used.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import irregular_basis, pairing, random_curves, streams
from oci.trajectory_learning.observations import Records

from . import (
    match_read,
    pfn_read,
    transport_curves,
    transport_numbers,
    transport_records,
)
from .confirm_models import digest
from .extra_panel import put


def comparison(obs, n, previous, confidence=None):
    curves, schema = random_curves.features(obs, n, confidence)
    np.testing.assert_allclose(
        curves, previous, equal_nan=True, rtol=1.0e-4, atol=1.0e-5
    )
    model = irregular_basis.Basis.fit(obs, n, confidence)
    if tuple(m.key for m in model.modes) != schema:
        raise ValueError("different channels")
    result = model.transform(obs, confidence)
    if (
        result.shape != previous.shape
        or np.isinf(result).any()
        or not np.array_equal(np.isnan(result), np.isnan(previous))
    ):
        raise ValueError("different patient coverage")
    return result


def checked(a, i, site, info):
    marker = a.out / "features" / f"{i}.json"
    path = marker.with_suffix(".npz")
    meta = json.loads(marker.read_text())
    if (
        meta["original"] != info["payload"]
        or meta["code"] != code()
        or meta["features"] != digest(path)
        or meta["profile"] != site.profile()
    ):
        raise ValueError("new observations, reader or population")
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"rows", "text", "recorded"}:
            raise ValueError("unexpected reader")
        np.testing.assert_array_equal(f["rows"], site.rows)
        values = {k: f[k] for k in ("text", "recorded")}
    for k, x in values.items():
        if x.shape != (len(site.rows), info[k + "_count"] * 4) or np.isinf(x).any():
            raise ValueError("unexpected features")
    return values, meta


def code():
    files = [
        Path(__file__),
        *(
            Path(v.__file__)
            for v in (
                irregular_basis,
                random_curves,
                pairing,
                pfn_read,
                streams,
                transport_curves,
                transport_numbers,
            )
        ),
    ]
    return {s.name: digest(s) for s in files}


def prepare(a, i, site, net, version):
    old, info = transport_curves.checked(a.source / "features", i, site, a.home)
    key = a.out / "features" / f"{i}.json"
    if (
        info["models"]["tagger"] != version
        or info["threshold"] != 0.80
        or not all(code().get(k) == v for k, v in info["code"].items())
    ):
        raise ValueError("different extraction model")
    if key.exists():
        checked(a, i, site, info)
        return
    cache, meta = transport_numbers.inputs(a, i, site.rows)
    if meta != info["input"]:
        raise ValueError("different input text")
    store = streams.Store.concatenate(
        list(streams.read_shards(cache, site.rows, "transport", block=64))
    )
    np.testing.assert_array_equal(store.rows, site.rows)
    tagged = pairing.predict(net, store, min_probability=info["threshold"])
    del store
    extracted = comparison(tagged.records, site.n, old["text"], tagged.score)
    direct = Records.load(a.home / "data" / str(i) / "numeric.npz", site.rows)
    observed = comparison(direct, site.n, old["recorded"])
    temp = key.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f, rows=site.rows, text=extracted, recorded=observed)
    path = key.with_suffix(".npz")
    temp.replace(path)
    put(
        key,
        {
            "original": info["payload"],
            "features": digest(path),
            "code": code(),
            "profile": site.profile(),
        },
    )
    checked(a, i, site, info)


def main(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)
    (a.out / "features").mkdir(parents=True, exist_ok=True)
    tagger = a.work / "matched/tagger.pt"
    net, _ = match_read.load(tagger, a.device)
    start = time.monotonic()
    for i, pop in enumerate(transport_records.populations(a.root)):
        prepare(a, i, pop, net, digest(tagger))
        print(i, pop.family, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path("lab/reader_work/transport_paths")
    )
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    main(p.parse_args())
