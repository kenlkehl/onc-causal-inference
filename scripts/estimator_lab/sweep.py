"""Run an open, unsealed development sweep and save only numeric scores."""

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.pseudo import working_response
from oci.estimator_lab.sparse import native, variants

from .development import designs, panel
from .metrics import fingerprint, long, score, summary


def simple(study):
    y, _ = working_response(study)
    mean = np.array([y[study.a == i].mean() for i in (0, 1)])
    return native(study, np.broadcast_to(mean, (len(study.query), 2)))


def candidate(study, version):
    if version in ("first", "full", "pair"):
        kwargs = {"full": {"triples": 0}, "pair": {"order": 2}}.get(version, {})
        return {"raw_means": simple(study), **variants(study, **kwargs)}
    if version == "direction":
        from oci.estimator_lab.projections import variants as project

        return project(study)
    if version == "pursuit":
        from oci.estimator_lab.pursuit import variants as pursue

        return pursue(study)
    if version == "joint":
        from oci.estimator_lab.joint import variants as joint

        return joint(study)
    raise ValueError(version)


def evaluate(ex, method):
    digest = fingerprint(ex)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as issues:
        warnings.simplefilter("always")
        fitted = method(ex.study)
    end = time.perf_counter()
    results = {name: score(pred, ex) for name, pred in fitted.items()}
    return {
        "labels": ex.labels,
        "sha": digest,
        "seconds": end - start,
        "warnings": [str(msg.message) for msg in issues],
        "scores": results,
    }


def run(index, parts, blocks, out, size, version, ot):
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    inputs = list(Path("oci/estimator_lab").glob("*.py")) + [
        Path(__file__),
        Path(__file__).with_name("development.py"),
        Path(__file__).with_name("metrics.py"),
    ]
    h = hashlib.sha256(b"".join(file.read_bytes() for file in sorted(inputs))).hexdigest()
    for i in range(index, blocks, parts):
        path = out / f"block_{i}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        tmp = path.with_suffix(".tmp")
        count = 0
        with tmp.open("w") as dest:
            for design in designs(i, size):
                if version in ("direction", "pursuit") and design["view"] == "raw":
                    continue
                for ex in panel(**design, ot=ot):
                    result = evaluate(ex, lambda s: candidate(s, version))
                    dest.write(
                        json.dumps(
                            {"block": i, "version": version, "source": h, **result}, allow_nan=False
                        )
                        + "\n"
                    )
                    count += 1
                    if count % 12 == 0:
                        print(i, count, round(time.monotonic() - start, 2), flush=True)
                        dest.flush()
        tmp.replace(path)
        print("finished", i, count, round(time.monotonic() - start, 2), flush=True)


def collect(out):
    paths = list(out.glob("block_*.jsonl"))
    fr = long(paths)
    rr = summary(fr)
    print(
        rr[["ot", "method", "cate", "avg", "gain", "arm", "cal", "cslope", "tslope"]]
        .round(3)
        .to_string(index=False)
    )
    for key in ("law", "order", "kind", "n", "view"):
        summary(fr, ("ot", key, "method")).to_csv(out / (key + ".csv"), index=False)
    rr.to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", nargs="?", type=int)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", default="small")
    p.add_argument("--version", default="first")
    p.add_argument("--ot", default=None)
    a = p.parse_args()
    if a.index is None:
        collect(a.out)
    else:
        run(a.index, a.parts, a.blocks, a.out, a.size, a.version, a.ot)
