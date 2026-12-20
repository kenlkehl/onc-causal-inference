"""Build anonymous views and pretreatment simulation inputs before assignment.

The structured file used for generating trials is kept separate. No array
contains a chosen treatment modifier, treatment or response.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oci.representation_lab import trajectory_posterior as tp

from . import extra_panel, path_study, reader_eval, trajectory_fit, trajectory_project
from .confirm_models import digest
from .history import DEVELOP

N = trajectory_fit.N
Q = 512
KEYS = 27
CONTEXT = (4096, 20480)
VIEWS = ("hard", "soft", "rank", "rotate", "record")


def temporal(z, keys):
    """Four separately defined summaries of untransformed recorded amounts."""
    order = np.argsort(z.channel, kind="stable")
    start = np.searchsorted(z.channel[order], np.arange(len(z.keys) + 1))
    result = np.full((z.n, len(keys), 4), np.nan, dtype=np.float32)
    for j, name in enumerate(keys):
        if name not in z.keys:
            continue
        k = z.keys.index(name)
        idx = order[start[k] : start[k + 1]]
        b = path_study.summaries(z.row[idx], z.day[idx], z.value[idx], z.n)
        result[:, j] = np.column_stack([tp.percentile(v, N) for v in b.T])
    return result


def align(a, name):
    ids, raw, notes = trajectory_project.forecasts(a.base, name, "full")
    if len(raw) != KEYS:
        raise ValueError("different measurement set")
    keys = tuple(sorted(raw))
    order = [raw.index(k) for k in keys]
    series = trajectory_fit.companion(a.series, "develop", name, ids)
    measured = tp.prepare(series, N, keys=keys).percentiles
    alternate = temporal(series, keys)
    fields = {
        "rank": notes["rank"][:, order],
        "hard": notes["hard"][:, order],
        "soft": notes["soft"][:, order],
        "distribution": measured,
        "motion": alternate,
    }
    return ids, keys, fields


def pool(blocks, n, context, seed):
    """Use the same nested samples and column permutations for all variants."""
    rng = np.random.default_rng(seed)
    if not len(blocks) or context > len(blocks) * n or n < 2:
        raise ValueError("invalid context")
    ids = np.concatenate([x[0] for x in blocks])
    if len(ids) != len(np.unique(ids)) or len({x[1] for x in blocks}) != 1:
        raise ValueError("different measurement sources or overlapping patients")
    for other, _, arrays in blocks:
        if (
            len(other) <= n
            or arrays.keys() != blocks[0][2].keys()
            or any(len(v) != len(other) for v in arrays.values())
        ):
            raise ValueError("different input matrices")
    take = rng.permutation(len(blocks) * n)[:context]

    def gather(name):
        values = [d[name] for _, _, d in blocks]
        return np.concatenate(
            (
                np.vstack([v[:n] for v in values])[take],
                np.vstack([v[n:] for v in values]),
            )
        )

    grade = gather("distribution")
    motion = gather("motion")
    d = grade.shape[1] * grade.shape[2]
    perm = rng.permutation(d)

    def flatten(x):
        return np.ascontiguousarray(x.reshape(len(x), d)[:, perm], dtype=np.float32)

    views = {k: flatten(gather(k)) for k in ("hard", "soft", "rank")}
    views["rotate"] = np.asarray(
        views["soft"] @ np.linalg.qr(rng.normal(size=(d, d)))[0], np.float32
    )
    views["record"] = flatten(
        np.where(np.isfinite(grade), np.where(grade >= 0.5, 1.0, -1.0), 0.0)
    )
    return views, {"distribution": grade, "motion": motion, "order": perm}


def verify(folder):
    marker = json.loads((folder / "manifest.json").read_text())
    if marker["source"] != digest(Path(__file__)) or set(marker["arrays"]) != {
        *VIEWS,
        "generation",
    }:
        raise ValueError("different preparation code")
    for k, file in marker["arrays"].items():
        if file != digest(folder / (k + ".npz")):
            raise ValueError("different recorded values")
    return marker


def main(a):
    if (a.out / "manifest.json").exists():
        print(extra_panel.checksum(verify(a.out)))
        return
    a.out.mkdir(exist_ok=True, parents=True)
    blocks = []
    sources = {}
    for name in DEVELOP:
        doc = a.base / "predicted" / name / "full.json"
        sources[name] = {
            "notes": digest(doc),
            "record": digest(a.series / "develop" / (name + ".npz")),
        }
        block = align(a, name)
        blocks.append(block)
        print(name, len(block[0]), len(block[1]), flush=True)
    views, gen = pool(blocks, N, CONTEXT[-1], 8258136)
    for key, v in views.items():
        if (
            v.shape != (CONTEXT[-1] + len(DEVELOP) * Q, tp.WIDTH * KEYS)
            or not np.isfinite(v).all()
        ):
            raise ValueError("nonfinite reader or incomplete population")
        np.savez(a.out / (key + ".npz"), values=v)
    np.savez(a.out / "generation.npz", **gen)
    marker = {
        "source": digest(Path(__file__)),
        "upstream": sources,
        "code": reader_eval.file_sha(
            [
                Path(x.__file__)
                for x in (tp, path_study, trajectory_fit, trajectory_project)
            ]
        ),
        "arrays": {k: digest(a.out / (k + ".npz")) for k in [*VIEWS, "generation"]},
    }
    extra_panel.put(a.out / "manifest.json", marker)
    print(extra_panel.checksum(verify(a.out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("lab/reader_work/probability"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data"))
    main(p.parse_args())
