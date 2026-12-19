"""Compare equal-history CNN and TinyOncBERT pathways and their union.

Both learn from the same patients. A separate comparison keeps the CNN that
trained on the full cohort and restricts the final projection fit only.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories

from . import shared_patients
from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .reader_features import save
from .series_read import axes

PAIRS = ("pfn", "masked", "moments")


def encode(reader, docs, device):
    data = SequenceStore(docs, reader.config.vocab, device=device)
    x = reader.predict(data, patients=32, limit=4096, bf16=False)
    if not np.isfinite(x).all() or len(x) != docs.n:
        raise ValueError("incomplete reading")
    return x


def load(path, token, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["tokenizer"] != token:
        raise ValueError("different preprocessing")
    model = FullReader(Architecture(**state["config"]))
    model.load_state_dict(state["reader"])
    return model.to(device).eval()


def neighbors(home, rows, frame=None):
    matrices = {}
    hashes = {}
    for kind in PAIRS:
        path = home / kind
        model = digest(path / "best.pt")
        if frame is None:
            target = path / "projection/shared.npz"
            name = "features"
        else:
            target = path / "values/develop" / (frame + ".npz")
            name = "unprojected"
        with np.load(target, allow_pickle=False) as f:
            version = (
                str(f["model"])
                if frame is None
                else json.loads(str(f["identity"]))["model"]
            )
            if version != model:
                raise ValueError("wrong numerical encoder")
            np.testing.assert_array_equal(f["rows"], rows)
            matrices[kind] = f[name]
        hashes[kind] = {"model": model, "data": digest(target)}
    return matrices, hashes


def alternatives(small, big, other):
    if (
        small.shape != big.shape
        or set(other) != set(PAIRS)
        or any(x.shape != small.shape for x in other.values())
    ):
        raise ValueError("need matched histories")
    return {
        "subcnn": small,
        "fullcnn": big,
        **{"with_" + k: np.column_stack((small, value)) for k, value in other.items()},
    }


def historical(a, nets):
    meta, docs, *_ = shared_patients.observations(a)
    model_spec = json.loads((a.out / "best.json").read_text())
    if any(model_spec[key] != v for key, v in meta.items()) or meta["trials"] == digest(
        a.other
    ):
        raise ValueError("wrong cohort or reused trial panel")
    all_rows, _, rows, _, site, reference, *_ = shared_patients.cohort(a)
    all_ids = np.sort(np.concatenate([r for _, r in all_rows]))
    extra, hashes = neighbors(a.home, rows)
    src = {
        "tokenizer": meta["tokenizer"],
        "small": digest(a.out / "best.pt"),
        "large": digest(a.large),
        "additional": hashes,
        "labels": digest(a.other),
        "code": digest(Path(__file__)),
        "regularization": a.penalty,
    }
    paths = a.out / "paired"
    path = paths / "setup.json"
    paths.mkdir(exist_ok=True)
    if path.exists():
        report = json.loads(path.read_text())
        if report["files"] != src:
            raise ValueError("different models, measurements or setting")
        output = {}
        for k, h in report["maps"].items():
            p = paths / (k + ".npz")
            if digest(p) != h:
                raise ValueError("changed projection")
            output[k] = Projection.load(p, src["small"])
        return output, digest(path)
    assignment, y = trials(a.other, all_ids, rows)
    vectors = [encode(network, docs, a.device) for network in nets]
    views = alternatives(*vectors, extra)
    output = {}
    hashes = {}
    stats = {}
    for k, x in views.items():
        model, diag = axes(
            x, assignment, y, site, reference, count=80, penalty=a.penalty
        )
        print(k, diag, flush=True)
        if model.basis.shape[1] != 80:
            raise ValueError("insufficient rank")
        output[k] = model
        stats[k] = diag
    for k, model in output.items():
        outfile = paths / (k + ".npz")
        if not outfile.exists():
            model.save(outfile, src["small"])
        else:
            previous = Projection.load(outfile, src["small"])
            np.testing.assert_allclose(previous.basis, model.basis, atol=1.0e-10)
            np.testing.assert_array_equal(previous.center, model.center)
        hashes[k] = digest(outfile)
    report = {"files": src, "maps": hashes, "stats": stats}
    path.write_text(
        json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    return output, digest(path)


def run(a):
    start = time.monotonic()
    token = digest(a.data / "tokenizer.json")
    nets = [load(p, token, a.device) for p in (a.out / "best.pt", a.large)]
    maps, version = historical(a, nets)
    for name, rows in split(a.root, "develop"):
        folder = a.data / "develop" / name
        raw, idx = Histories.load(folder, token, "develop")
        data = raw.subset(shared_patients.restrict(idx, rows))
        extra, hashes = neighbors(a.home, rows, name)
        values = alternatives(
            *(encode(reader, data, a.device) for reader in nets), extra
        )
        if set(values) != set(maps):
            raise ValueError("missing projection")
        measurements = {"view_" + k: maps[k].transform(v) for k, v in values.items()}
        info = {
            "maps": version,
            "matching": hashes,
            "index": digest(folder / "records.npz"),
            "text": digest(folder / "tokens.bin"),
        }
        dest = a.out / "values/develop" / (name + ".npz")
        save(dest, info, rows, "develop", measurements)
        print(name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    shared_patients.options(parser)
    parser.add_argument(
        "--large", type=Path, default=Path("lab/neural/parallel/best.pt")
    )
    parser.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    parser.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    parser.add_argument("--penalty", type=float, default=0.15)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.32)
    run(args)
