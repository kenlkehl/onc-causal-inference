"""Development only. Structured, hidden and lexical measurement stress cases."""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.interaction import coupled, focused
from oci.estimator_lab.joint import Options, mean_prediction
from oci.estimator_lab.orthogonal import heterogeneous, residualize
from oci.estimator_lab.pseudo import working_response
from oci.estimator_lab.sparse import native
from oci.estimator_lab.study import Study

from .development import Example
from .metrics import fingerprint, score


def nuisance(i):
    n = (2048, 5000)[(i // 2) % 2]
    p = (32, 500)[i % 2]
    rng = np.random.default_rng([738882, i])
    x = rng.choice([-1.0, 1.0], (n + 512, p))
    f, g, h = x[:, rng.choice(p, 3, replace=False)].T
    a = (rng.random(n) < 0.5 + 0.3 * f[:n] * g[:n]).astype(int)
    uniform = rng.random(n)
    for law, d in [("null", 0.0), ("cancellation", -0.162), ("reinforcement", 0.162)]:
        prob = 0.5 + 0.135 * (g * h)[:, None] + d * (f * h)[:, None] * (np.arange(2) - 0.5)
        y = uniform < prob[np.arange(n), a]
        s = Study(x[:n], a, y, x[n:], "binary")
        yield Example(
            s, prob[n:], 1.0, {"ot": "binary", "law": law, "seed": i, "n": n, "p": p, "view": "raw"}
        )


def variants(study):
    y, _ = working_response(study)
    base = make_library(study, y)
    a = study.a
    r, u, z = residualize(study)
    inter = coupled(base, a, y)
    focus = focused(base, a, y, r, u)
    both = coupled(focus, a, y)
    settings = Options(sweeps=4, prior_precision=8, effects=12, effect_odds=0.65)
    preds = {}
    for k, lib in [("base", base), ("coupled", inter), ("residual", focus), ("both", both)]:
        raw = mean_prediction(lib, a, y, settings)
        preds[k] = native(study, raw)
    if study.outcome != "continuous":
        preds["link"] = native(
            study,
            mean_prediction(
                both,
                a,
                y,
                Options(nonlinear=True, sweeps=5, prior_precision=20, effects=12, effect_odds=0.65),
            ),
        )
    for name, lib in [("ordinary_r", base), ("focused_r", both)]:
        t = heterogeneous(lib, r, u)
        e, m = z.T
        preds[name] = native(study, np.column_stack([m - e * t, m + (1.0 - e) * t]))
    return preds


def examples(name, i):
    from . import notes_panel

    if name == "cancel":
        yield from nuisance(i)
    elif name == "charted":
        for ex in notes_panel.studies("notes_develop", i):
            if ex.labels["view"] == "documented":
                yield ex
        for ex in notes_panel.studies("notes_richer", i):
            if ex.labels["view"] == "raw64_tasks_logcosh_axis":
                yield ex
    else:
        from .banks import studies

        yield from studies(name, i)


def run(panel, part, parts, count, out, version):
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    if version == "nuisance":
        model = variants
    else:
        raise ValueError("unsupported estimator")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for i in range(part, count, parts):
            path = out / f"block_{i}.jsonl"
            if path.exists():
                raise FileExistsError(path)
            tmp = path.with_suffix(".tmp")
            with tmp.open("w") as f:
                for ex in examples(panel, i):
                    result = model(ex.study)
                    scores = {name: score(val, ex) for name, val in result.items()}
                    f.write(
                        json.dumps(
                            {"labels": ex.labels, "sha": fingerprint(ex), "scores": scores},
                            allow_nan=False,
                            default=lambda v: v.item(),
                        )
                        + "\n"
                    )
            tmp.replace(path)
            print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel", required=True)
    p.add_argument("--version", default="nuisance")
    a = p.parse_args()
    run(a.panel, a.part, a.parts, a.count, a.out, a.version)
