"""Cross-fit the study-weight network for factual calibration research.

One row is a whole study, with statistics derived from randomized follow-up.
Neither hyperparameter selection within a fold nor its feature scaling may
depend on the responses subsequently used to measure its residual errors.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import fit
from .confirm_models import digest
from .transport_eval import PROJECTION

FOLDS = 4
CONFIGS = ((), (24,), (40, 20))


def parts(n):
    if n < 100:
        raise ValueError("too few studies")
    folds = np.random.default_rng(781829).permutation(n) % FOLDS
    for i in range(FOLDS):
        held = folds == i
        select = np.random.default_rng(783912 + i).random(n) < 0.18
        train = np.flatnonzero(~held & ~select)
        valid = np.flatnonzero(~held & select)
        if len(train) < 3 or len(valid) < 3:
            raise ValueError("empty training split")
        yield train, valid, np.flatnonzero(held)


def train_fold(data, indices, i, save):
    train, valid, held = indices
    x = data["features"]
    mean = x[train].mean(0)
    spread = np.maximum(1e-4, x[train].std(0))
    z = torch.tensor(np.clip((x - mean) / spread, -4.0, 4.0), dtype=torch.float32)
    training = torch.from_numpy(train)
    selection = torch.from_numpy(valid)
    g = torch.tensor(data["gram"], dtype=torch.float32)
    c = torch.tensor(data["rhs"], dtype=torch.float32)
    weights = torch.tensor([[1.0, 0.45], [1.0, 0.8]])
    out = []
    for j, hidden in enumerate(s for s in CONFIGS for _ in range(3)):
        cache = save / f"fold_{i}_model_{j}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["idx"], held)
                pred = f["weights"]
        else:
            net, epoch, hist = fit.fit(
                z, g, c, training, selection, weights, 6080247 + 100 * j, hidden, 125
            )
            with torch.no_grad():
                net.eval()
                pred = fit.gate(z[held], net).numpy().astype(float)
            tmp = cache.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, idx=held, weights=pred, epoch=epoch, loss=hist)
            tmp.replace(cache)
            print(i, j, epoch, len(hist), round(hist[epoch], 5), flush=True)
        if (
            pred.shape != (len(held), 4, 14)
            or not np.isfinite(pred).all()
            or pred.min() < 0
            or not np.allclose(pred.sum(-1), 1.0)
        ):
            raise ValueError("invalid fold predictions")
        out.append(pred)
    return np.mean(out, 0)


def run(a):
    torch.set_num_threads(1)
    if digest(a.model) != PROJECTION:
        raise ValueError("wrong reference")
    x = fit.load(a.broad, 16384, True)
    y = fit.load(a.limited, 6144, True, limited=True)
    all_data = {k: np.concatenate([x[k], y[k]]) for k in x}
    ok = all_data["info"][:, -1] > 0
    keep = {k: data[ok] for k, data in all_data.items()}
    n = len(keep["features"])
    if n != 22519:
        raise ValueError("mismatched training population")
    import json

    expected = json.loads(a.reference.read_text())["input_sha256"]
    if expected != sha256(b"".join(v.tobytes() for v in keep.values())).hexdigest():
        raise ValueError("wrong historical statistics")
    version = sha256(
        (
            expected + digest(Path(__file__)) + digest(Path(fit.__file__)) + PROJECTION
        ).encode()
    ).hexdigest()
    a.out.mkdir(exist_ok=True, parents=True)
    lock = a.out / "folds.txt"
    if not lock.exists():
        with lock.open("x") as f:
            f.write(version + "\n")
    if lock.read_text().strip() != version:
        raise ValueError("changed fitting settings, inputs or scripts")
    folds = np.full(n, -1, dtype=int)
    w = np.zeros((n, 4, 14))
    data = {k: keep[k] for k in ("features", "gram", "rhs")}
    for i, indices in enumerate(parts(n)):
        test = indices[-1]
        folds[test] = i
        w[test] = train_fold(data, indices, i, a.out)
    if np.min(folds) < 0:
        raise ValueError("omitted study")
    print("complete", n, version, flush=True)
    dest = a.out / "held.npz"
    # Subtract the gram and vector for the average to remove all intercepts.
    # Keep the variation terms for both midpoint and contrast.
    q = data["gram"][:, :, 0, 14:, 14:] - data["gram"][:, :, 1, 14:, 14:]
    b = data["rhs"][:, :, 0, 14:] - data["rhs"][:, :, 1, 14:]
    values = {
        "fold": folds,
        "features": data["features"],
        "weights": w,
        "gram": q,
        "rhs": b,
        "code": version,
    }
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            for k, v in values.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, **values)
        tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--broad", type=Path, default=Path("lab/broad"))
    p.add_argument("--limited", type=Path, default=Path("lab/support"))
    p.add_argument("--model", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("lab/reader_work/calibration/directions.json"),
    )
    run(p.parse_args())
