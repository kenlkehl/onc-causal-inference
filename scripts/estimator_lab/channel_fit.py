"""Fit channel-specific temporal measurements from auxiliary randomized studies.

Use records restricted to the training corpus. The deployed measurements
use only dates, codes and values. Outcome labels are absent in export mode.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.events import EventStore
from oci.note_learning.full_text import Architecture, FullReader
from oci.representation_lab import channel
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale

from . import series_inputs
from .confirm_models import digest
from .event_train import groups, trials
from .raw_histories import split
from .reader_features import save
from .reader_holdout import select
from .series_fit import partitions
from .trial_summary import pool


def gram(x, y, device):
    """Use the GPU only for the large contractions. Keep small eigensystems in FP64."""
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    n = len(x)
    h = (x.T @ y) / n
    g = (x.T @ x) / n
    correction = (x.T @ (x * y.square().sum(1, keepdim=True))) / n
    k = (h @ h.T * n - correction) / (n - 1)

    def symmetric(m):
        out = m.cpu().numpy().astype(float)
        return 0.5 * (out + out.T)

    return channel.Moments(symmetric(g), symmetric(k))


def label(y, a, r, subset):
    if not np.isin(a[subset], [0, 1]).all() or y.shape != a.shape:
        raise ValueError("invalid treatment assignments")
    center = y[r].mean(0, dtype=np.float64)
    scale = y[r].std(0, dtype=np.float64)
    if scale.min() < 1.0e-6:
        raise ValueError("reference response constant")
    z = ((y[subset] - center) / scale).astype(np.float32)
    sign = 2 * a[subset].astype(np.float32) - 1
    return np.concatenate([z, sign * z], axis=1)


def within(x, site):
    if len(site) != len(x) or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("invalid panel")
    x = x.astype(np.float32, copy=True)
    for j in np.unique(site):
        key = np.flatnonzero(site == j)
        x[key] -= x[key].mean(0, dtype=np.float64)
    return x


def train_scale(x, site, t):
    # The same affine transformation applies to all subsequent groups.
    center = x[t].mean(0, dtype=np.float64)
    z = within(x[t], site[t])
    scale = np.sqrt(z.var(0, dtype=np.float64) + 0.01**2)
    return center.astype(np.float32), scale.astype(np.float32)


def serial(root):
    manifest = root / "manifest.json"
    return (
        digest(Path(series_inputs.__file__))
        + digest(manifest)
        + json.loads(manifest.read_text())["corpus_manifest_sha256"]
    )


def fit(a):
    start = time.monotonic()

    def log(*s):
        print(*s, round(time.monotonic() - start, 1), flush=True)

    if a.rank < 16:
        raise ValueError("expected at least 16 directions")
    total = split(a.root, "auxiliary")
    ids, site, reference, t, v = partitions(total)
    spec, check, obs, full_ids, order, group, r, tt, vv = groups(a)
    if digest(a.other) == spec["trials"]:
        raise ValueError("trial panel must differ from training panel")
    for left, right in [(ids, order), (site, group), (reference, r), (t, tt), (v, vv)]:
        np.testing.assert_array_equal(left, right)
    cfg = {
        "reader": check,
        "agreement": digest(a.other),
        "module": digest(Path(channel.__file__)),
        "code": digest(Path(__file__)),
        "rank": a.rank,
        "files": {},
        "normalization": digest(a.root / "manifest.json"),
    }
    state = torch.load(a.net, map_location="cpu", weights_only=True)
    base = FullReader(Architecture(**state["config"]))
    base.load_state_dict(state["reader"])
    text = pool(
        base.eval().to(a.device),
        EventStore(obs, a.device),
        mixed=torch.device(a.device).type == "cuda",
    )
    del base, obs
    log("frozen text", text.shape)
    seen = np.zeros(len(ids), bool)
    seen[t] = True
    records = []
    source = serial(a.root)
    cfg["record_source"] = source
    for key, people in total:
        path = a.data / "auxiliary" / (key + ".npz")
        cfg["files"][key] = digest(path)
        records.append(Records.load(path, people, source))
    scale = Scale.fit(records, [seen[site == i] for i in range(len(total))])
    log("channels", len(scale.keys))
    features = []
    for obs, (key, _) in zip(records, total, strict=True):
        values = channel.basis(obs, scale)
        log(key, values.shape)
        features.append(values)
    x = np.concatenate(features)
    del features, records
    center, size = train_scale(x, site, t)
    x -= center
    x /= size
    tx, sd = train_scale(text, site, t)
    text = (text - tx) / sd
    treatment, response = trials(a.other, full_ids, ids)

    def sample(ix):
        z = np.concatenate([text[ix], x[ix].reshape(len(ix), -1)], axis=1)
        y = label(response, treatment, r, ix)
        return gram(within(z, site[ix]), y, a.device)

    train = sample(t)
    valid = sample(v)
    n = text.shape[1]
    log("matrices", train.gram.shape)
    files = {"center": center, "size": size}
    report = {}
    for mode in ("main", "additional"):
        # When accounting for the frozen prose reader, only residuals
        # enter the optimization. Deployment uses the original signals.
        def adjust(m, mode=mode):
            return (
                m.remove(n, 0.005)
                if mode == "additional"
                else channel.Moments(m.gram[n:, n:], m.agreement[n:, n:])
            )

        basis = adjust(train)
        check = adjust(valid)
        result = channel.choose(basis, x.shape[-1], a.rank)
        if len(result.group) != a.rank:
            raise ValueError("too few nonzero directions")
        for key, g in asdict(result).items():
            files[mode + "_" + key] = g
        validations = []
        for j, d in zip(result.group, result.vector, strict=True):
            index = j * x.shape[-1] + np.arange(x.shape[-1])
            var = d @ check.gram[np.ix_(index, index)] @ d
            if var <= 1.0e-8:
                validations.append(None)
            else:
                score = d @ check.agreement[np.ix_(index, index)] @ d / var
                check = check.remove_one(index, d)
                validations.append(float(score))
        report[mode] = {
            "channels": len(np.unique(result.group)),
            "held": validations,
            "fit": result.score.tolist(),
        }
        log(mode, report[mode]["channels"], np.nansum(np.asarray(validations, float)))
    a.out.mkdir(parents=True, exist_ok=False)
    dest = a.out / "direction.npz"
    with dest.open("xb") as f:
        np.savez(f, **files)
    info = {
        "config": cfg,
        "scale": asdict(scale),
        "report": report,
        "sha256": digest(dest),
    }
    (a.out / "fit.json").write_text(
        json.dumps(info, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    log("complete", info["sha256"])


def export(a):
    doc = a.out / "fit.json"
    info = json.loads(doc.read_text())
    mapping = a.out / "direction.npz"
    cfg = info["config"]
    if (
        digest(mapping) != info["sha256"]
        or digest(Path(channel.__file__)) != cfg["module"]
        or digest(a.root / "manifest.json") != cfg["normalization"]
        or digest(Path(__file__)) != cfg["code"]
        or serial(a.root) != cfg["record_source"]
    ):
        raise ValueError("reader or source changed")
    scale = Scale(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in info["scale"].items()}
    )
    extra = a.group == "extra"
    studies = select(a.root) if extra else split(a.root, a.group)
    for key, rows in studies:
        source = (
            a.extra / key / "numeric.npz"
            if extra
            else a.data / a.group / (key + ".npz")
        )
        data = Records.load(
            source, rows, cfg["normalization"] if extra else cfg["record_source"]
        )
        features = channel.basis(data, scale)
        values = {}
        with np.load(mapping, allow_pickle=False) as f:
            z = (features - f["center"]) / f["size"]
            for mode in ("main", "additional"):
                m = channel.Picks(
                    *[f[mode + "_" + k] for k in ("group", "vector", "score")]
                )
                out = m.transform(z)
                if out.shape != (len(rows), cfg["rank"]) or not np.isfinite(out).all():
                    raise ValueError("invalid measurements")
                for count in sorted({16, 32, cfg["rank"]}):
                    if count <= cfg["rank"]:
                        values[f"view_{mode}{count}"] = out[:, :count].astype(
                            np.float32
                        )
        save(
            a.out / "values" / a.group / (key + ".npz"),
            {"patient_records": digest(source), "map": digest(doc)},
            rows,
            a.group,
            values,
        )
        print(key, len(rows), len(values), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "export"])
    p.add_argument("out", type=Path)
    p.add_argument("--group", choices=["develop", "extra"], default="develop")
    p.add_argument("--data", type=Path, default=Path("lab/series/data"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work/extra"))
    p.add_argument("--net", type=Path, default=Path("lab/neural/parallel/best.pt"))
    p.add_argument("--records", type=Path, default=Path("lab/events/parallel"))
    p.add_argument(
        "--outcomes", type=Path, default=Path("lab/chart_tasks/parallel.npz")
    )
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "fit":
        if torch.device(args.device).type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.32)
        fit(args)
    else:
        export(args)
