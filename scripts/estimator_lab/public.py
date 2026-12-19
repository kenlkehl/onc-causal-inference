"""Repeat earlier unsealed cases. Gold outcomes are confined to the outer scorer."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.study import Study

from .development import Example
from .sweep import candidate, evaluate


def original(meta, data, embedded=0):
    from scripts.pfn_estimator.evaluate import fingerprint

    x, a, y, ev, mu, tau, unit = data
    n = len(a)
    s = Study(x[:n], a, y, x[n:], meta["ot"], ev, 1.0 if ev is not None else None, embedded)
    return Example(
        s,
        np.column_stack([mu, mu + tau]),
        unit,
        dict(meta, n=n, p=x.shape[1], old_sha=fingerprint(data)),
    )


def clinical(j):
    from oci.tabular_pfn.unified_challenge import clinical_studies

    seed = 745240 + j
    n = 1280
    for obs in [0, 1]:
        for v in clinical_studies(
            seed,
            n,
            128,
            randomized=not obs,
            sign=(-1.0) ** j,
            widths=(32 if j % 4 in (0, 3) else 500,),
        ):
            meta = {
                "ot": v["endpoint"],
                "seed": seed,
                "law": v["law"],
                "form": v["modifier_form"],
                "obs": obs,
            }
            data = (
                v["X"],
                v["t"][:n],
                v["y"][:n],
                v["event"][:n] if v["event"] is not None else None,
                v["true_y0"][n:],
                v["true_ite"][n:],
                1.0,
            )
            yield original(meta, data)


def examples(panel, i):
    if panel == "clinical":
        yield from clinical(i)
    elif panel == "placement":
        from scripts.pfn_estimator.arm_evidence import families

        for law, data in families(700530 + i):
            yield original({"ot": "binary", "law": law, "seed": 700530 + i}, data)
    elif panel == "rotation":
        from scripts.pfn_estimator.representation import populations

        for meta, data in populations(i):
            if meta["coding"] == "distributed":
                yield original(meta, data, 32)
    elif panel == "nested":
        from scripts.pfn_estimator.nested import cases

        design = json.loads(Path("outputs/nested.json").read_text())
        for meta, data in cases(design["populations"][i : i + 1]):
            yield original(meta, data)
    else:
        raise ValueError(panel)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel", default="clinical")
    p.add_argument("--version", default="first")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for i in np.random.default_rng(4820).permutation(a.blocks)[a.part :: a.parts]:
        file = a.out / f"block_{i}.jsonl"
        if file.exists():
            raise FileExistsError(file)
        tmp = file.with_suffix(".tmp")
        with tmp.open("w") as f:
            for ex in examples(a.panel, int(i)):
                row = evaluate(ex, lambda s: candidate(s, a.version))
                f.write(
                    json.dumps(
                        dict(version=a.version, **row), allow_nan=False, default=lambda r: r.item()
                    )
                    + "\n"
                )
            print(i, round(time.monotonic() - start, 2), flush=True)
        tmp.replace(file)
