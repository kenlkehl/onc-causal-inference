"""Learn trial-informed axes on historical patients and audit their transfer."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.events import EventStore
from oci.note_learning.full_text import Architecture, FullReader
from oci.representation_lab import response_axes as lab

from .confirm_models import digest
from .event_train import groups, trials
from .joined_read import join
from .raw_histories import split
from .reader_features import save
from .trial_summary import pool

ANCHORS = ("mixture", "linear", "diagonal", "curvature")


def aux(a):
    spec, source, obs, all_ids, ids, site, ref, t, v = groups(a)
    key = digest(a.joined)
    if key in (spec["trials"], digest(a.earlier)):
        raise ValueError("need different response tasks")
    state = torch.load(a.net, map_location="cpu", weights_only=True)
    reader = FullReader(Architecture(**state["config"]))
    reader.load_state_dict(state["reader"])
    reader.eval().to(a.device)
    values = pool(
        reader, EventStore(obs, a.device), mixed=torch.device(a.device).type == "cuda"
    )
    info = {
        "reader": source,
        "trial": key,
        "eta": a.level,
        "steps": a.steps,
        "mode": a.mode,
        "rank": a.rank,
        "seed": a.seed,
        "fit": a.fit,
        "criterion": digest(Path(lab.__file__)),
        "run": digest(Path(__file__)),
    }
    if a.mode == "joined":
        with np.load(a.numeric / "auxiliary.npz") as f:
            info["series"] = str(f["reader"])
            if info["series"] != digest(a.series):
                raise ValueError("changed temporal supervision")
            info["series_readout"] = digest(a.numeric / "basis.npz")
            values = join(values, f["features"], ids, f["rows"])
    assigned, response = trials(a.joined, all_ids, ids)
    reference = np.zeros(len(ids), dtype=bool)
    reference[ref] = True
    if not 0 < a.fit < assigned.shape[1]:
        raise ValueError("need a validation block")
    labels = lab.responses(assigned, response, reference)
    return values, torch.as_tensor(labels, device=a.device), site, t, v, info


def learn(a):
    start = time.monotonic()
    x, y, site, t, v, spec = aux(a)
    print(
        "histories",
        x.shape,
        y.shape,
        len(t),
        len(v),
        round(time.monotonic() - start, 1),
        flush=True,
    )
    i = torch.as_tensor(t, device=y.device)
    cut = 2 * a.fit
    yt = y[:, :cut].index_select(0, i)
    space, init = lab.subspace(x[t], yt, site[t], a.rank)
    center = x[t].mean(0, dtype=np.float64)
    z = torch.as_tensor((x - center) @ space, device=y.device, dtype=y.dtype)
    first = lab.halves(site[t], a.seed)

    def estimate(rows, yt):
        ii = torch.as_tensor(np.flatnonzero(rows), device=y.device)
        return lab.moments(
            z.index_select(0, i[ii]), yt.index_select(0, ii), site[t][rows]
        )

    u, w = estimate(first, yt), estimate(~first, yt)
    del yt
    print(
        "moments",
        u.slope.shape,
        u.second.shape,
        round(time.monotonic() - start, 1),
        flush=True,
    )
    initial = torch.as_tensor(init, device=y.device, dtype=y.dtype)
    results = {}
    traces = {}
    matrices = {}
    rng = np.random.default_rng(a.seed + 1)
    subsets = rng.permutation(t)[: 3 * 4096].reshape(3, 4096)
    for k in ANCHORS:
        if k == "mixture":
            r, tr = initial, []
        elif k == "linear":
            r, tr = lab.rotate(u, w, initial, steps=a.steps, level=a.level, pairs=0.0)
        elif k == "diagonal":
            diagonal, tr = lab.diagonalize(u, w, initial, steps=a.steps)
            r = diagonal
        else:
            r, tr = lab.rotate(u, w, diagonal, steps=a.steps, level=a.level, pairs=2.0)
        if not torch.allclose(
            r.T @ r, torch.eye(a.rank, device=y.device), atol=2.0e-5, rtol=2.0e-5
        ):
            raise ValueError("lost orthogonality")
        traces[k] = tr
        results[k] = [
            lab.predictive_audit(z @ r, y[:, cut:], site, rows, v) for rows in subsets
        ]
        matrices[k] = space @ r.double().cpu().numpy()
        print(
            k,
            "steps",
            len(tr),
            tr[:1],
            tr[-1:],
            "validation",
            {
                j: round(np.mean([d[j] for d in results[k]]), 6).item()
                for j in results[k][0]
            },
            round(time.monotonic() - start, 1),
            flush=True,
        )
    a.out.mkdir(exist_ok=False, parents=True)
    fn = a.out / "map.npz"
    np.savez(fn, center=center, **matrices)
    doc = {"spec": spec, "map": digest(fn), "trace": traces, "validation": results}
    (a.out / "fit.json").write_text(
        json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


def export(a):
    folder = a.out / "values"
    spec = json.loads((a.out / "fit.json").read_text())
    record = spec["spec"]
    mapping = a.out / "map.npz"
    if digest(mapping) != spec["map"] or record["mode"] != a.mode:
        raise ValueError("changed orientation")
    with np.load(mapping) as f:
        maps = {k: f[k] for k in ANCHORS}
        center = f["center"]
    for name, rows in split(a.root, "develop"):
        fn = name + ".npz"
        file = a.encoded / "develop" / fn
        identity = {"curve": spec["map"], "text": digest(file)}
        with np.load(file) as f:
            if (
                str(f["model"]) != record["reader"]
                or str(f["group"]) != "develop"
                or not bool(f["bf16"])
            ):
                raise ValueError("changed text model")
            np.testing.assert_array_equal(rows, f["rows"])
            x = f["learned_sequence"]
        if a.mode == "joined":
            series = a.numeric / "values" / "develop" / fn
            identity["series"] = digest(series)
            with np.load(series) as f:
                if (
                    not str(f["model"]).startswith(record["series_readout"])
                    or str(f["group"]) != "develop"
                ):
                    raise ValueError("changed timeline model")
                x = join(x, f["learned_sequence"], rows, f["rows"])
        values = {"view_" + a.mode + "_" + k: (x - center) @ m for k, m in maps.items()}
        save(folder / "develop" / fn, identity, rows, "develop", values)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=["text", "joined"])
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--net", type=Path, default=Path("lab/neural/parallel/best.pt"))
    p.add_argument("--series", type=Path, default=Path("lab/series/reader/best.pt"))
    p.add_argument("--numeric", type=Path, default=Path("lab/neural/combinedSeries"))
    p.add_argument("--encoded", type=Path, default=Path("lab/neural/parallel/values"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--outcomes", type=Path, default=Path("lab/chart_tasks/parallel.npz")
    )
    p.add_argument("--records", type=Path, default=Path("lab/events/parallel"))
    p.add_argument("--joined", type=Path, default=Path("lab/chart_tasks/joined.npz"))
    p.add_argument("--earlier", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--seed", type=int, default=843912)
    p.add_argument("--rank", type=int, default=80)
    p.add_argument("--fit", type=int, default=2048)
    p.add_argument("--level", type=float, default=0.036)
    p.add_argument("--steps", type=int, default=45)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.export_only:
        if torch.device(args.device).type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.35)
        learn(args)
    export(args)
