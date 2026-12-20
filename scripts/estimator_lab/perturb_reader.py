"""Orient the frozen neural text reader by perturbing auxiliary histories.

This script only processes the auxiliary and development portions of the
unsealed synthetic training set. Its inputs are raw pre-index notes and
existing encoders. No treatment study is simulated here.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import full_text
from oci.note_learning.records import Histories
from oci.representation_lab import evidence_direction as edit

from . import patient_axes as source
from . import scramble_axes
from .confirm_models import digest
from .extra_panel import put
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people
from .series_fit import partitions

METHODS = {
    "rotated": ("span", "note", "patient", "orthogonal"),
    "full": ("span", "note"),
    "unlabeled": ("span", "note"),
}
FAMILY = {"parallel": ("rotated", "full"), "no_trials": ("unlabeled",)}


def fingerprint():
    return {
        path.name: digest(path)
        for path in (
            Path(__file__),
            Path(edit.__file__),
            Path(full_text.__file__),
            Path(source.__file__),
            Path(scramble_axes.__file__),
        )
    }


def sample(groups, learn=128, test=32):
    """Equal patient count by site and no overlap with held-out histories."""
    ids, sites, _, tr, va = partitions(groups)
    used = []
    for i, (name, _) in enumerate(groups):
        batch = []
        for pool, n in [(tr, learn), (va, test)]:
            available = pool[sites[pool] == i]
            if n < 2 or len(available) < n:
                raise ValueError("insufficient histories")
            batch.append(ids[available[:n]])
        used.append((name, *batch))
    return used


def pairs(patients, repeats, seed):
    """Patient difference control, within population and analysis fold."""
    n = len(patients)
    if n <= 1 or len(repeats) != n or np.any(np.asarray(repeats) < 0):
        raise ValueError("incorrect number of patient changes")
    idx = np.repeat(np.arange(n), repeats)
    other = (idx + np.random.default_rng(seed).integers(1, n, len(idx))) % n
    return patients[other] - patients[idx]


def linear(a, key, sha, d):
    # Projecting unit shifts gives the linear part, even in the presence of
    # centering. All direction fitting takes place after this transformation.
    mat, meta = source.rotate(a, key, sha, np.vstack([np.zeros((1, d)), np.eye(d)]))
    return mat[1:] - mat[:1], meta


def harvest(a, net, docs, order, bases, seed):
    store = full_text.SequenceStore(docs, net.config.vocab, device=a.device)
    num = store.sizes(128)
    result = {
        (key, field): []
        for key in bases
        for field in ("span", "note", "patient", "count")
    }
    maps = {
        k: torch.as_tensor(v, device=a.device, dtype=torch.float32)
        for k, v in bases.items()
    }
    by_site = {k: [] for k in bases}
    with torch.inference_mode():
        for batch in full_text.batches(order, num, patients=12, tiles=2300):
            ref, spans, notes = edit.modify(net, store.pack(batch), span=8)
            for key, basis in maps.items():
                x, count = edit.select(spans, basis, len(batch), 32)
                y, _ = edit.select(notes, basis, len(batch), 32)
                result[key, "span"].append(x)
                result[key, "note"].append(y)
                result[key, "count"].append(count)
                by_site[key].append((ref @ basis).cpu().numpy())
    for key in bases:
        counts = np.concatenate(result.pop((key, "count")))
        rows = np.concatenate(by_site[key])
        if len(rows) != len(order):
            raise ValueError("wrong patient order")
        result[key, "patient"].append(pairs(rows, counts, seed))
    return {k: np.concatenate(v) for k, v in result.items()}


def model(a, checkpoint, token):
    path = source.reader(a, checkpoint) / "best.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    info = json.loads(path.with_suffix(".json").read_text())
    if token != info["tokenizer"]:
        raise ValueError("wrong text vocabulary")
    if checkpoint == "unlabeled" and (info.get("trials") or info.get("supplement")):
        raise ValueError("unlabeled reader had trial information")
    net = full_text.FullReader(full_text.Architecture(**state["config"]))
    net.load_state_dict(state["reader"])
    return net.to(a.device).eval(), digest(path)


def collect(a, family):
    started = time.monotonic()
    keys = FAMILY[family]
    token = digest(a.data / "tokenizer.json")
    net, sha = model(a, keys[-1], token)
    models, info = {}, {}
    for key in keys:
        models[key], info[key] = linear(a, key, sha, net.config.width)
    root = a.out / family
    root.mkdir(parents=True, exist_ok=True)
    for i, (site, tr, va) in enumerate(sample(split(a.root, "auxiliary"))):
        folder = a.data / "auxiliary" / site
        name = root / (site + ".npz")
        provenance = {
            "token": token,
            "checkpoint": sha,
            "fit": info,
            "code": fingerprint(),
            "train": people(tr),
            "check": people(va),
            "records": digest(folder / "records.npz"),
            "words": digest(folder / "tokens.bin"),
        }
        if not name.exists():
            histories, ids = Histories.load(folder, token, "auxiliary")
            seq = np.argsort(ids)
            found = {}
            for j, (group, subset) in enumerate((("train", tr), ("check", va))):
                order = seq[np.searchsorted(ids[seq], subset)]
                np.testing.assert_array_equal(ids[order], subset)
                items = harvest(a, net, histories, order, models, 51333 + 2 * i + j)
                for (key, field), x in items.items():
                    found[f"{group}_{key}_{field}"] = x
            tmp = name.with_suffix(".partial")
            with tmp.open("xb") as f:
                np.savez(f, meta=json.dumps(provenance, sort_keys=True), **found)
            tmp.replace(name)
        with np.load(name, allow_pickle=False) as f:
            if json.loads(str(f["meta"])) != provenance:
                raise ValueError("different history")
        print(family, site, i, round(time.monotonic() - started, 1), flush=True)


def fit(a):
    """Independent fits, all fixed before reading development vectors."""
    started = time.monotonic()
    metadata = {"code": fingerprint(), "fits": {}, "input": {}}
    groups = split(a.root, "auxiliary")
    token = digest(a.data / "tokenizer.json")
    for family, keys in FAMILY.items():
        paths = []
        source_id = digest(source.reader(a, keys[-1]) / "best.pt")
        for site, tr, va in sample(groups):
            p = a.out / family / (site + ".npz")
            with np.load(p, allow_pickle=False) as f:
                rec = json.loads(str(f["meta"]))
                if (
                    rec["code"] != metadata["code"]
                    or rec["token"] != token
                    or rec["checkpoint"] != source_id
                    or rec["train"] != people(tr)
                    or rec["check"] != people(va)
                ):
                    raise ValueError("wrong perturbation inputs")
                for key in keys:
                    if linear(a, key, source_id, 128)[1] != rec["fit"][key]:
                        raise ValueError("different map")
            paths.append(p)
            metadata["input"][f"{family}/{site}"] = digest(p)
        for key in keys:
            for method in METHODS[key]:
                name = f"{key}_{method}"
                field = "span" if method == "orthogonal" else method
                ridge = 1.0 if method == "orthogonal" else 0.05
                data = []
                for phase in ("train", "check"):
                    pieces = []
                    for path in paths:
                        with np.load(path, allow_pickle=False) as f:
                            pieces.append(f[f"{phase}_{key}_{field}"])
                    data.append(np.concatenate(pieces).astype(float))
                learn, check = data
                rotation, log = edit.orient(
                    learn, regularization=ridge, device=a.device
                )
                np.testing.assert_allclose(
                    rotation.concentration(learn)[1], log[-1], atol=1.0e-8
                )
                initial, goal = rotation.concentration(check)
                target = a.out / (name + ".npz")
                with target.open("xb") as fp:
                    np.savez(
                        fp,
                        matrix=rotation.matrix,
                        whitening=rotation.whitening,
                        turn=rotation.rotate,
                        history=log,
                    )
                metadata["fits"][name] = {
                    "before": initial,
                    "after": goal,
                    "train": len(learn),
                    "test": len(check),
                    "last": log[-1],
                    "map": digest(target),
                    "checkpoint": source_id,
                    "prior": rec["fit"][key],
                }
                print(
                    name,
                    len(learn),
                    round(initial, 4),
                    round(goal, 4),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    put(a.out / "study.json", metadata)
    apply(a)


def apply(a):
    file = a.out / "study.json"
    status = json.loads(file.read_text())
    if status["code"] != fingerprint():
        raise ValueError("changed computation")
    excluded = np.concatenate([v for _, v in split(a.root, "auxiliary")])
    for site, rows in split(a.root, "develop"):
        if np.intersect1d(rows, excluded).size:
            raise ValueError("overlap with auxiliary patients")
        data, meta = {}, {"fit": digest(file)}
        for key, choices in METHODS.items():
            path = source.reader(a, key) / "values" / "develop" / (site + ".npz")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                if str(f["group"]) != "develop":
                    raise ValueError("wrong partition")
                model_id = (
                    str(f["model"])
                    if key != "unlabeled"
                    else json.loads(str(f["identity"]))["reader"]["net"]
                )
                raw, info = source.rotate(a, key, model_id, f[source.VECTORS[key]])
            if key == "rotated":
                with np.load(
                    a.home / "rotation/develop" / (site + ".npz"), allow_pickle=False
                ) as f:
                    np.testing.assert_array_equal(f["rows"], rows)
                    np.testing.assert_allclose(
                        f["view_rotate1"], raw, rtol=5.0e-6, atol=5.0e-6
                    )
            meta[key] = digest(path)
            for how in choices:
                name = f"{key}_{how}"
                detail = status["fits"][name]
                target = a.out / (name + ".npz")
                if (
                    detail["map"] != digest(target)
                    or detail["prior"] != info
                    or detail["checkpoint"] != model_id
                ):
                    raise ValueError("different reader or orientation")
                with np.load(target, allow_pickle=False) as w:
                    data["view_edit_" + name] = (raw @ w["matrix"]).astype(np.float32)
        save(
            a.out / "values" / "develop" / (site + ".npz"), meta, rows, "develop", data
        )
        print(site, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=(*FAMILY, "fit", "apply"))
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--original", type=Path, default=Path("lab/neural/parallel"))
    p.add_argument("--basis", type=Path, default=Path("lab/neural/dirPaired"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.085)
    if args.action == "fit":
        fit(args)
    elif args.action == "apply":
        apply(args)
    else:
        collect(args, args.action)
