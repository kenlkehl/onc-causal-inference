"""Separate historical supervision of an encoder from the choice of axes.

Use stored, frozen historical and development embeddings. The reorientation
only has access to assigned treatments and outcomes in the historical sample.
No diagnostic regressions or future treatment predictions enter these fits.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people
from .series_read import axes

# Select architecture, historical questions for its representation, then
# the entirely separate historical questions to orient the learned features.
PLAN = {
    "intact": ("pfn", "all", "all"),
    "intact_hidden": ("masked", "all", "all"),
    "omitted": ("pfn", "quantity", "quantity"),
    "omitted_hidden": ("masked", "quantity", "quantity"),
    "other": ("pfn", "other", "other"),
    "encoder": ("pfn", "all", "quantity"),
    "axes": ("pfn", "quantity", "all"),
}
PENALTIES = (0.15, 0.12, 0.10, 0.08)


@dataclass
class Sample:
    x: np.ndarray
    rows: np.ndarray
    site: np.ndarray
    ref: np.ndarray
    spec: dict
    model: str
    folder: Path
    mapping: str
    panel: str


def design(info, kind):
    if (
        info["config"]["kind"] != kind
        or info["spec"]["stride"] != 4
        or info["spec"]["sites"] != 21
    ):
        raise ValueError("unmatched encoder")
    return {
        **{k: info[k] for k in ("seed", "lr", "epochs", "batch", "patience", "mixed")},
        "config": {k: v for k, v in info["config"].items() if k != "kind"},
        "study": {
            k: v for k, v in info["spec"].items() if k not in ("targets", "trials")
        },
    }


def load(folder, kind, targets, trials_hash):
    m = folder / "best.pt"
    info = torch.load(m, map_location="cpu", weights_only=True)["info"]
    spec = info["spec"]
    if spec["targets"] != targets or spec["trials"] != trials_hash:
        raise ValueError("unexpected source trial")
    hist = folder / "projection"
    meta = json.loads((hist / "summary.json").read_text())
    token = digest(m)
    if (
        meta["panel"] != digest(hist / "shared.npz")
        or meta["control"]["model"] != token
        or meta["axes"] != digest(hist / "axes.npz")
    ):
        raise ValueError("mismatched encoder metadata")
    with np.load(hist / "shared.npz", allow_pickle=False) as f:
        x, rows, site, ref = (f[k] for k in ("features", "rows", "site", "ref"))
        if (
            str(f["model"]) != token
            or spec["order"] != people(rows)
            or x.shape != (len(rows), 128)
            or not np.isfinite(x).all()
            or len(np.unique(rows)) != len(rows)
            or ref.dtype != np.bool_
            or len(site) != len(rows)
            or ref.shape != site.shape
        ):
            raise ValueError("invalid historical measurements")
    return Sample(
        x,
        rows,
        site,
        ref,
        design(info, kind),
        token,
        folder,
        meta["axes"],
        meta["panel"],
    )


def match(samples):
    first = next(iter(samples.values()))
    for item in samples.values():
        if item.spec != first.spec or any(
            not np.array_equal(getattr(item, k), getattr(first, k))
            for k in ("rows", "site", "ref")
        ):
            raise ValueError("different patients or learning protocol")
    return first


def rotations(samples, observed, count=80):
    first = match(samples)
    for penalty in PENALTIES:
        models = {}
        stats = {}
        for name, (kind, enc, orient) in PLAN.items():
            item = samples[kind, enc]
            a, y = observed[orient]
            model, d = axes(
                item.x, a, y, first.site, first.ref, count=count, penalty=penalty
            )
            if model.basis.shape[1] != count:
                break
            models[name] = model
            stats[name] = d
        if set(models) == set(PLAN):
            return models, stats, penalty
    raise ValueError("no common full-rank penalty")


def held(item, key, rows):
    file = item.folder / "values/develop" / (key + ".npz")
    with np.load(file, allow_pickle=False) as f:
        meta = json.loads(str(f["identity"]))
        x = f["unprojected"]
        if (
            str(f["group"]) != "develop"
            or meta["model"] != item.model
            or meta["axes"] != item.mapping
            or not np.array_equal(f["rows"], rows)
            or x.shape != (len(rows), item.x.shape[1])
            or np.intersect1d(item.rows, rows).size
            or not np.isfinite(x).all()
        ):
            raise ValueError("unexpected evaluation embeddings")
    return x, meta["source"], digest(file)


def run(a):
    library = {
        "all": a.original,
        "quantity": a.out / "quantity",
        "other": a.out / "other",
    }
    files = {
        k: (d / "canonical.npz", d / "parallel.npz", d / "other.npz")
        for k, d in library.items()
    }
    hashes = {k: [digest(p) for p in group] for k, group in files.items()}
    if len({v for values in hashes.values() for v in values}) != 9:
        raise ValueError("expected three different sets with independent projections")
    readers = sorted({(kind, enc) for kind, enc, _ in PLAN.values()})
    samples = {}
    for kind, enc in readers:
        d = (a.work if enc == "all" else library[enc]) / kind
        samples[kind, enc] = load(d, kind, *hashes[enc][:2])
    first = match(samples)
    ids = np.sort(np.concatenate([r for _, r in split(a.root, "auxiliary")]))
    if len(first.rows) != 21396 or first.ref.sum() != 1081 or len(ids) != 84945:
        raise ValueError("unexpected historical budget")
    obs = {k: trials(paths[2], ids, first.rows) for k, paths in files.items()}
    if any(
        a0.shape != y.shape or y.shape != (len(first.rows), 1536)
        for a0, y in obs.values()
    ):
        raise ValueError("unmatched projection questions")
    model, stats, penalty = rotations(samples, obs)
    print("common", penalty, flush=True)
    record = {
        "plan": {k: list(v) for k, v in PLAN.items()},
        "history": hashes,
        "code": digest(Path(__file__)),
        "penalty": penalty,
        "statistics": stats,
        "embeddings": {k + "_" + n: i.panel for (k, n), i in samples.items()},
    }
    dest = a.out / "reprojection.json"
    if dest.exists() and json.loads(dest.read_text()) != record:
        raise ValueError("historical fit changed")
    dest.write_text(
        json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    for key, rows in split(a.root, "develop"):
        panel = {k: held(item, key, rows) for k, item in samples.items()}
        if any(v[1] != panel[readers[0]][1] for v in panel.values()):
            raise ValueError("different input texts")
        info = {
            "fit": digest(dest),
            "measurements": {k + "_" + n: v[2] for (k, n), v in panel.items()},
        }
        values = {}
        for name, (kind, enc, orient) in PLAN.items():
            x = panel[kind, enc][0]
            v = model[name].transform(x).astype(np.float32)
            values["view_" + name] = v
            if enc == orient == "all" and penalty == 0.15:
                # Verify that both control branches reproduce the original
                # quarter-size historical comparison on all patients.
                path = a.work / "width15" / kind / "values/develop" / (key + ".npz")
                with np.load(path, allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["rows"], rows)
                    np.testing.assert_allclose(
                        f["view_" + kind], v, atol=2e-5, rtol=2e-5
                    )
        save(a.out / "values/develop" / (key + ".npz"), info, rows, "develop", values)
        print(key, len(values), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--original", type=Path, default=Path("lab/chart_tasks"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    run(p.parse_args())
