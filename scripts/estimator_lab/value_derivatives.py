"""Recover feature directions from the way a frozen reader uses a number.

Only auxiliary histories participate in fitting the orientation. The clinical
evaluation is on the six development populations and occurs in a separate
command. No trial is run here and no structured inputs are used at deployment.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.representation_lab import evidence_direction as edit
from oci.representation_lab import number_direction as gradients
from oci.representation_lab.streams import Store, expand, stops

from . import perturb_reader as prior
from . import scramble_axes
from .confirm_models import digest
from .extra_panel import put
from .pfn_read import checkpoint
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people

CONFIG = {
    "trial": (
        ("rotate", "changes", 0.05),
        ("rotate", "spin", 1.0),
        ("hidden", "features", 0.05),
        ("hidden", "turn", 1.0),
    ),
    "paired": (("hidden", "history", 0.05), ("hidden", "history_turn", 1.0)),
}


def subset(s, ix):
    """Gather only the sampled histories and free the rest of the shard."""
    b = s.batch(ix, "cpu")

    def ptr(owner):
        return stops(np.bincount(owner.numpy(), minlength=len(b.days)))

    ix = np.asarray(ix)
    docs, _ = expand(s.patient, ix)
    numbers, _ = expand(s.mention_ptr, docs)
    z = Store(
        s.rows[ix],
        s.counts[ix],
        stops(b.lengths),
        b.days,
        b.chunks.numpy(),
        ptr(b.chunk_note),
        b.anchors.numpy(),
        b.values.numpy(),
        s.pos[numbers],
        s.keys[numbers],
        ptr(b.mention_note),
    )
    z.validate()
    return z


def selected(cache, raw, site, record, wanted):
    doc = raw / "auxiliary" / site
    if (
        record["tokens"] != digest(doc / "tokens.bin")
        or record["notes"] != digest(doc / "records.npz")
        or record["block"] != 64
        or record["group"] != "auxiliary"
    ):
        raise ValueError("unmatched stored clinical histories")
    with np.load(doc / "records.npz", allow_pickle=False) as f:
        ids = f["patients"]
    parts = []
    for j in range(0, len(ids), 64):
        seq = ids[j : j + 64]
        ix = np.flatnonzero(np.isin(seq, wanted))
        if not len(ix):
            continue
        src = cache / "auxiliary" / site / f"{j:06d}.npz"
        with np.load(src, allow_pickle=False) as f:
            if json.loads(str(f["identity"])) != record:
                raise ValueError("different embedding source")
        s = Store.load(src)
        np.testing.assert_array_equal(s.rows, seq)
        parts.append(subset(s, ix))
    st = Store.concatenate(parts)
    order = st.rows.argsort()
    where = order[np.searchsorted(st.rows[order], wanted)]
    np.testing.assert_array_equal(wanted, st.rows[where])
    return st, where


def response(net, st, order, maps, device, block):
    # No outcome or context data are needed to select the largest changes.
    mats = {
        k: torch.as_tensor(v, device=device, dtype=torch.float32)
        for k, v in maps.items()
    }
    samples = {k: [] for k in mats}
    total = eligible = 0
    for j in range(0, len(order), 24):
        ix = order[j : j + 24]
        b = st.batch(ix, device)
        _, diff = gradients.sensitivities(net, b, block=block)
        total += len(b.values)
        eligible += len(diff.patient)
        for key, matrix in mats.items():
            val, _ = edit.select(diff, matrix, len(ix), 32)
            samples[key].append(val)
    return {k: np.concatenate(v) for k, v in samples.items()}, total, eligible


def matrix(a, sha):
    if a.kind == "paired":
        return None, None, {"hidden": np.eye(128)}
    p = a.home / "whole/pfn/projection/axes.npz"
    proj = Projection.load(p, sha)
    prior_rotation = scramble_axes.fixed_rotation(80, scramble_axes.SEEDS[0])
    return (
        proj,
        prior_rotation,
        {"hidden": np.eye(128), "rotate": proj.basis @ proj.rotation @ prior_rotation},
    )


def identity(a):
    folder = a.home / ("whole" if a.kind == "trial" else "paired_numbers")
    net = folder / "pfn/best.pt"
    sha = digest(net)
    proj, rot, maps = matrix(a, sha)
    keys = [
        Path(__file__),
        Path(gradients.__file__),
        Path(edit.__file__),
        Path(prior.__file__),
        Path(scramble_axes.__file__),
    ]
    ver = {
        "network": sha,
        "code": {k.name: digest(k) for k in keys},
        "kind": a.kind,
        "block": a.block,
    }
    if proj is not None:
        ver.update(
            {
                "projection": digest(folder / "pfn/projection/axes.npz"),
                "seed": scramble_axes.SEEDS[0],
            }
        )
    return folder, net, ver, proj, rot, maps


def align(rotation, post):
    """Per reference axis, best squared alignment with any estimated axis.

    No sign or assignment is estimated for the transformation. Used only
    after fitting as a geometric diagnostic on the known artificial rotation.
    """
    x = rotation @ post
    a = x * x / (x * x).sum(0)
    return float(np.mean(a.max(1)))


def compute(a):
    start = time.monotonic()
    tag = a.kind
    folder, path, ver, _proj, r, maps = identity(a)
    out = a.out / tag
    out.mkdir(exist_ok=True, parents=True)
    net, spec = checkpoint(path, a.device)
    if (
        net.cfg.kind != "pfn"
        or spec["stride"] != 1
        or spec["sites"] != 21
        or ((spec["trials"] is None) != (tag == "paired"))
    ):
        raise ValueError("incorrect historical model")
    if tag == "paired" and spec["targets"] != digest(folder / "targets.npz"):
        raise ValueError("different structured question set")
    net = net.reader.eval().requires_grad_(False)
    logs = {}
    chunks = []
    counts = np.zeros(2, dtype=np.int64)
    for i, (site, tr, va) in enumerate(prior.sample(split(a.root, "auxiliary"))):
        wanted = np.r_[tr, va]
        record = {"source": ver, "order": people(wanted), "n": len(tr)}
        dest = out / (site + ".npz")
        if not dest.exists():
            st, order = selected(a.cache, a.raw, site, spec["records"][site], wanted)
            parts = {}
            count = [0, 0]
            for group, idx in (
                ("train", order[: len(tr)]),
                ("check", order[len(tr) :]),
            ):
                sample, n, touched = response(net, st, idx, maps, a.device, a.block)
                count[0] += n
                count[1] += touched
                for key, mat in sample.items():
                    parts[group + "_" + key] = mat
            temp = dest.with_suffix(".partial")
            with temp.open("xb") as f:
                np.savez(
                    f,
                    count=np.asarray(count),
                    meta=json.dumps(record, sort_keys=True),
                    **parts,
                )
            temp.replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            if json.loads(str(f["meta"])) != record:
                raise ValueError("stale changes")
            counts += f["count"]
        logs[site] = digest(dest)
        chunks.append(dest)
        print(site, i, round(time.monotonic() - start, 1), flush=True)
    results = {"version": ver, "input": logs, "counts": counts.tolist(), "fit": {}}
    for key, name, ridge in CONFIG[tag]:
        data = []
        for group in ("train", "check"):
            pieces = []
            for path in chunks:
                with np.load(path, allow_pickle=False) as f:
                    pieces.append(f[group + "_" + key])
            data.append(np.concatenate(pieces).astype(float))
        train, check = data
        model, history = edit.orient(train, regularization=ridge, device=a.device)
        out_file = out / (name + ".npz")
        if out_file.exists():
            with np.load(out_file, allow_pickle=False) as stored:
                np.testing.assert_allclose(
                    stored["matrix"], model.matrix, atol=1e-6, rtol=1e-6
                )
        else:
            with out_file.open("xb") as f:
                np.savez(f, matrix=model.matrix, history=history)
        before, after = model.concentration(check)
        stats = {
            "before": before,
            "after": after,
            "sha": digest(out_file),
            "learn": len(train),
            "check": len(check),
        }
        if key == "rotate":
            stats.update(
                {"original": align(r, np.eye(len(r))), "found": align(r, model.matrix)}
            )
        results["fit"][name] = stats
        print(name, stats, flush=True)
    put(out / "study.json", results)
    apply(a)


def apply(a):
    folder, _, ver, proj, r, _ = identity(a)
    out = a.out / a.kind
    status = json.loads((out / "study.json").read_text())
    if status["version"] != ver:
        raise ValueError("new reader")
    avoid = np.concatenate([idx for _, idx in split(a.root, "auxiliary")])
    for site, ids in split(a.root, "develop"):
        if np.intersect1d(ids, avoid).size:
            raise ValueError("not an independent study")
        root = folder / ("pfn" if a.kind == "trial" else "")
        src = root / "values/develop" / (site + ".npz")
        transform = {}
        with np.load(src, allow_pickle=False) as f:
            np.testing.assert_array_equal(ids, f["rows"])
            tag = json.loads(str(f["identity"]))
            if str(f["group"]) != "develop":
                raise ValueError("wrong split")
            if a.kind == "trial":
                if tag["model"] != ver["network"] or tag["axes"] != ver["projection"]:
                    raise ValueError("wrong trial features")
                states = f["unprojected"]
                np.testing.assert_allclose(
                    f["view_pfn"], proj.transform(states), atol=1e-5, rtol=1e-5
                )
                transform["view_diff_rotate"] = f["view_pfn"] @ r
                transform["view_diff_hidden"] = states
            else:
                if tag["pfn"] != ver["network"]:
                    raise ValueError("wrong paired features")
                states = f["view_linked_pfn_hidden"]
        for key, name, _ in CONFIG[a.kind]:
            source = transform["view_diff_rotate"] if key == "rotate" else states
            file = out / (name + ".npz")
            if status["fit"][name]["sha"] != digest(file):
                raise ValueError("changed matrix")
            with np.load(file, allow_pickle=False) as f:
                transform["view_diff_" + name] = (source @ f["matrix"]).astype(
                    np.float32
                )
        meta = {"source": digest(src), "result": digest(out / "study.json")}
        save(out / "values/develop" / (site + ".npz"), meta, ids, "develop", transform)
        print(site, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=("trial", "paired"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.10)
    if args.apply:
        apply(args)
    else:
        compute(args)
