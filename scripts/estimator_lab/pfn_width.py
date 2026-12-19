"""Remap all historical learned note readers to a matched prediction width.

The frozen encoders are reused. Rank is checked before using a new study.
Selection of a common regularization is based only on historical direction
counts. No prediction scores or query labels are consulted.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oci.note_learning.directions import Projection

from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .reader_features import save
from .reader_holdout import select
from .series_read import axes


def learn(a, source, kind):
    panel = source / "projection/shared.npz"
    meta = json.loads((source / "projection/summary.json").read_text())
    data = source / "best.pt"
    spec = {
        "model": digest(data),
        "features": digest(panel),
        "observations": digest(a.other),
        "code": digest(Path(__file__)),
        "rank": a.rank,
        "penalty": a.penalty,
        "kind": kind,
    }
    if (
        meta["panel"] != spec["features"]
        or meta["control"]["other"] != spec["observations"]
        or meta["control"]["model"] != spec["model"]
    ):
        raise ValueError("mismatched auxiliary measurements")
    dest = a.out / kind
    dest.mkdir(parents=True, exist_ok=True)
    record = dest / "basis.json"
    file = dest / "basis.npz"
    if record.exists():
        info = json.loads(record.read_text())
        if info["fit"] != spec or digest(file) != info["digest"]:
            raise ValueError("reader or input changed")
        return Projection.load(file, spec["model"]), info
    ids = np.sort(np.concatenate([p for _, p in split(a.root, "auxiliary")]))
    with np.load(panel) as f:
        x, rows, site, ref = (f[k] for k in ("features", "rows", "site", "ref"))
        if str(f["model"]) != spec["model"]:
            raise ValueError("changed reader")
    t, y = trials(a.other, ids, rows)
    result, diag = axes(x, t, y, site, ref, count=a.rank, penalty=a.penalty)
    print(kind, diag, flush=True)
    if result.basis.shape[1] != a.rank:
        raise ValueError("not enough directions")
    result.save(file, spec["model"])
    info = {"fit": spec, "digest": digest(file), "diagnostic": diag}
    record.write_text(
        json.dumps(info, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    return result, info


def run(a):
    for kind in a.kinds:
        source = a.home / kind
        model, meta = learn(a, source, kind)
        out = a.out / kind / "values" / a.group
        groups = select(a.root) if a.group == "extra" else split(a.root, a.group)
        for key, rows in groups:
            file = source / "values" / a.group / (key + ".npz")
            with np.load(file) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                origin = json.loads(str(f["identity"]))
                if (
                    origin["model"] != meta["fit"]["model"]
                    or str(f["group"]) != a.group
                ):
                    raise ValueError("wrong source")
                values = model.transform(f["unprojected"])
            save(
                out / file.name,
                {"map": meta["digest"], "input": digest(file)},
                rows,
                a.group,
                {"view_" + kind: values},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("kinds", choices=["pfn", "moments", "masked"], nargs="+")
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--group", choices=["develop", "extra"], default="develop")
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--penalty", type=float, default=0.20)
    p.add_argument("--rank", type=int, default=80)
    run(p.parse_args())
