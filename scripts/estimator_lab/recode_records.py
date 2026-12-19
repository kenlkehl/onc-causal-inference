"""Re-encode the same dated records through fixed unknown feature maps.

The mapping parameters remain on the simulator side. Preparing embeddings
uses no patient outcomes. Fitting later receives historical assignment and
observed response arrays from different trials and different cancers.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.events import EventStore
from oci.note_learning.full_text import Architecture, FullReader

from . import pooled_input
from .confirm_models import digest
from .event_train import groups
from .trial_summary import pool


def variants(x, width=500):
    """Fixed for all auxiliary and target people in any one condition."""
    rng = np.random.default_rng(4044430)
    k = x.shape[1]
    if width <= k:
        raise ValueError("need space for extra directions")
    yield "original", x
    q = np.linalg.qr(rng.normal(size=(width, width)))[0]
    # Anisotropic expanding linear map of full row rank.
    yield "expanded", x @ (np.geomspace(0.35, 2.8, k)[:, None] * q[:k])
    perturb = rng.normal(size=(len(x), width - k)) * 0.60
    yield "clutter", np.column_stack((x, perturb)) @ q
    # No claim of linear recoverability for entrywise nonlinearities with noise.
    yield "nonlinear", np.tanh(2.2 * (x @ q[:k])) + 0.18 * rng.normal(size=(len(x), width))


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    spec, version, obs, all_ids, aux, site, ref, _, _ = groups(a)
    spec_reader = digest(a.bundle / "model.json")
    if (
        digest(a.bundle / "sequence.pt") != version
        or spec_reader != "0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf"
    ):
        raise ValueError("unexpected frozen reader")
    with np.load(a.features, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta["sha"] != spec_reader or meta["group"] != "develop":
            raise ValueError("wrong target readers")
        ids = data["ids"]
        np.testing.assert_array_equal(
            ids, pooled_input.partition(pooled_input.split(a.root, "develop"))
        )
        target = data["features"][:, : meta["w"]]
    if np.intersect1d(ids, all_ids).size:
        raise ValueError("overlapping source and destination patients")
    f = torch.load(a.net, map_location="cpu", weights_only=True)
    net = FullReader(Architecture(**f["config"]))
    net.load_state_dict(f["reader"], strict=True)
    hidden = pool(net.eval().to(a.device), EventStore(obs, torch.device(a.device)), mixed=False)
    measure = Projection.load(a.bundle / "basis.npz", version)
    z = measure.transform(hidden)
    if z.shape != (len(aux), target.shape[1]):
        raise ValueError("inconsistent populations")
    r = np.zeros(len(aux), dtype=bool)
    r[ref] = True
    a.out.mkdir(exist_ok=False, parents=True)
    files = {}
    for name, x in variants(np.vstack([z, target])):
        path = a.out / (name + ".npz")
        with path.open("xb") as out:
            np.savez(out, source=x[: len(aux)], target=x[len(aux) :])
        files[name] = digest(path)
        print(name, x.shape, flush=True)
    patients = a.out / "cohorts.npz"
    with patients.open("xb") as out:
        np.savez(out, aux=aux, site=site, reference=r, people=all_ids, query=ids)
    cfg = {
        "reader": spec_reader,
        "features": digest(a.features),
        "files": files,
        "patients": digest(patients),
        "creation": digest(Path(__file__)),
        "prior": spec["trials"],
        "directions": digest(a.earlier),
    }
    (a.out / "manifest.json").write_text(json.dumps(cfg, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--net", type=Path, default=Path("lab/neural/relative/best.pt"))
    p.add_argument("--records", type=Path, default=Path("lab/events/relative"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--outcomes", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--earlier", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--features", type=Path, default=Path("lab/pooled/checked.npz"))
    p.add_argument("--bundle", type=Path, default=Path("research_models/learned_history"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
