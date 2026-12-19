"""Link two pretreatment views on separate synthetic training cohorts.

The encoder learns shared directions of note histories and structured
histories. It has no dependency on a treatment generator or on documented
target values. The only accepted data source here is the training split.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

# Split entire disease families. These are unsealed Stream C training records.
DEVELOP = ("breast_q04", "liver_q02", "lung_q02", "ovary_q01", "rectum_q03", "testis_q04")
CHECK = ("cervix_q01", "glioma_q01", "kidney_q04", "melanoma_q03", "prostate_q02", "thyroid_q01")


def cohorts(root):
    m = json.loads((root / "manifest.json").read_text())
    index = np.load(root / "train" / "cohort_index.int32.npy")
    for i in np.unique(index):
        record = m["cohorts"][i]
        if record["split"] != "train" or int((index == i).sum()) != record["patients"]:
            raise ValueError("training cohort index changed")
    names = [c["cohort"] for c in m["cohorts"]]
    family = {names.index(c) for c in DEVELOP + CHECK}
    exclude = {m["cohorts"][i]["cancer"] for i in family}
    fit = [
        i
        for i, c in enumerate(m["cohorts"])
        if c["split"] == "train" and c["cancer"] not in exclude
    ]
    keep = np.isin(index, fit)
    if not len(fit) or keep.sum() < 4000:
        raise ValueError("empty auxiliary training split")
    groups = {name: np.flatnonzero(index == names.index(name)) for name in DEVELOP + CHECK}
    if any(keep[g].any() or len(g) < 4500 for g in groups.values()):
        raise ValueError("patient overlap or missing cohort")
    return m, index, keep, groups


def summaries(emb, day, parts, offset, n_types):
    """Pooling, recency contrast and utilization descriptors. No labels."""
    count = np.diff(offset)
    if count.min() < 1 or offset[0] != 0 or offset[-1] != len(day) or len(emb) != len(day):
        raise ValueError("invalid note offsets")
    if np.max(day) > 0 or not np.isfinite(emb).all() or not np.isfinite(day).all():
        raise ValueError("invalid or post-index record")
    w = np.exp(np.maximum(-40.0, day / 60.0))
    raw = emb.astype(np.float32)

    def aggregate(a):
        return np.add.reduceat(a, offset[:-1], axis=0)

    mean = aggregate(raw) / count[:, None]
    trend = aggregate(raw * w[:, None]) / aggregate(w)[:, None] - mean
    types = parts[:, 0]
    if types.min() < 0 or types.max() >= n_types:
        raise ValueError("unknown note type index")
    codes = np.eye(n_types, dtype=np.float32)[types]
    scalars = np.column_stack([day, parts[:, 1], day > -60.0, day > -14.0, day > -180.0])
    contrasts = np.column_stack(
        [
            np.log1p(aggregate(codes)),
            np.log1p(aggregate(codes * w[:, None])),
            aggregate(scalars) / count[:, None],
            np.log1p(count),
            day[offset[:-1]],
            day[offset[1:] - 1],
        ]
    )
    return np.column_stack([mean, trend, contrasts]).astype(np.float32)


def aggregate(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    meta, index, _, _ = cohorts(root)
    load = lambda k: np.load(root / "train" / (k + ".npy"), mmap_mode="r")
    emb, day, parts, off = map(
        load,
        ["note_embs.fp16", "note_days.fp32", "note_timeline_parts.int32", "note_offsets.int64"],
    )
    if len(off) != len(index) + 1 or off[-1] != len(emb):
        raise ValueError("inconsistent training cache")
    start = time.monotonic()
    block = 768
    pieces = []
    for i in range(0, len(index), block):
        offsets = off[i : i + block + 1]
        r = slice(offsets[0], offsets[-1])
        pieces.append(
            summaries(emb[r], day[r], parts[r], offsets - offsets[0], len(meta["note_types"]))
        )
        if i % (block * 25) == 0:
            print("features", i, round(time.monotonic() - start, 1), flush=True)
    np.save(dest / "notes.npy", np.vstack(pieces))


def normalize(x, keep):
    center = np.mean(x[keep], axis=0, dtype=np.float64)
    sd = np.maximum(1.0e-6, np.std(x[keep], axis=0, dtype=np.float64))
    return np.clip((x - center) / sd, -6.0, 6.0), center, sd


def invsqrt(g, ridge):
    d, u = np.linalg.eigh(g)
    return (u / np.sqrt(np.maximum(0.0, d) + ridge)) @ u.T


def canonical(left, right, keep, k=32):
    """Regularized canonical correlation. Fit once without the evaluation families."""
    x, xc, xs = normalize(left, keep)
    y, yc, ys = normalize(right, keep)
    a = x[keep].copy()
    b = y[keep].copy()
    n = len(a)
    w1 = invsqrt(a.T @ a / n, 0.15)
    w2 = invsqrt(b.T @ b / n, 0.15)
    u, c, vt = np.linalg.svd(w1 @ (a.T @ b / n) @ w2, full_matrices=False)
    lx = w1 @ u[:, :k]
    ly = w2 @ vt[:k].T
    return (
        (x @ lx).astype(np.float32),
        (y @ ly).astype(np.float32),
        {"left": lx, "right": ly, "xc": xc, "xs": xs, "yc": yc, "ys": ys, "spectrum": c[:k]},
    )


def fit(root, dest):
    _, _, keep, sets = cohorts(root)
    left = np.load(dest / "notes.npy", mmap_mode="r")
    right = np.column_stack(
        [np.load(root / "train" / f"{k}.fp32.npy") for k in ("x_struct", "x_presence")]
    )
    a, b, pars = canonical(left, right, keep)
    print("auxiliary train", keep.sum(), "learned directions", len(pars["spectrum"]))
    print("development", sum(len(sets[k]) for k in DEVELOP))
    print("confirmation", sum(len(sets[k]) for k in CHECK))
    np.savez_compressed(dest / "params.npz", **pars)
    np.save(dest / "note_projection.npy", a)
    np.save(dest / "event_projection.npy", b)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    if not args.fit_only:
        aggregate(args.root, args.dest)
    fit(args.root, args.dest)
