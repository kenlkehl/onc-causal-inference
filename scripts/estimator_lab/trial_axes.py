"""Fit sparse clinical directions using a second independent set of factual trials.

The auxiliary sequences and outcomes enter only the fit command. The apply
command needs only the learned matrix and the vectors from a frozen reader.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.note_learning.directions import Projection, fit


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(a):
    import torch

    from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
    from oci.note_learning.records import Histories

    from .raw_histories import split
    from .sequence_trials import digest

    torch.set_num_threads(1)
    start = time.monotonic()
    info = json.loads(a.reader.with_name("best.json").read_text())
    model_id = sha(a.reader)
    task_id = sha(a.trials)
    if info["trials"] == task_id:
        raise ValueError("use a second set of randomized tasks")
    checkpoint = torch.load(a.reader, map_location="cpu", weights_only=True)
    vocab = sha(a.data / "tokenizer.json")
    if checkpoint["tokenizer"] != vocab or info["tokenizer"] != vocab:
        raise ValueError("vocabulary mismatch")
    net = FullReader(Architecture(**checkpoint["config"]))
    net.load_state_dict(checkpoint["reader"], strict=True)
    net.to(a.device).eval()
    aux = split(a.root, "auxiliary")
    allowed = np.sort(np.concatenate([r for k, r in aux]))
    chosen = info["controls"].get("indices") or list(range(len(aux)))
    parts = []
    ids = []
    groups = []
    ref = []
    rng = np.random.default_rng(19351)
    for idx in chosen:
        name, rows = aux[idx]
        documents, orig = Histories.load(a.data / "auxiliary" / name, vocab, "auxiliary")
        pos = np.argsort(orig)
        np.testing.assert_array_equal(orig[pos], rows)
        markers = rng.permutation(len(rows))[: round(0.05 * len(rows))]
        store = SequenceStore(
            documents, net.config.vocab, device=a.device, cache=a.device.startswith("cuda")
        )
        z = net.predict(store, rows=pos, limit=a.limit, patients=48, bf16=a.bf16)
        parts.append(z)
        ids.append(rows)
        groups.append(np.full(len(rows), idx))
        ref.append(markers + sum(map(len, ids[:-1])))
        del store
        print(name, z.shape, round(time.monotonic() - start, 1), flush=True)
    x = np.concatenate(parts)
    ids = np.concatenate(ids)
    ref = np.concatenate(ref)
    if digest(ids[ref]) != info["ref_sha"] or len(ids) != len(np.unique(ids)):
        raise ValueError("patient partition mismatch")
    hold = np.zeros(len(x), dtype=bool)
    hold[ref] = True
    location = np.searchsorted(allowed, ids)
    np.testing.assert_array_equal(ids, allowed[location])
    with np.load(a.trials, allow_pickle=False) as f:
        if set(f.files) != {"identity", "response", "treatment"} or str(f["identity"]) != digest(
            allowed
        ):
            raise ValueError("wrong auxiliary trial file")
        y = f["response"][location]
        t = f["treatment"][location]
    group = np.concatenate(groups)
    print("fitting", x.shape, y.shape, round(time.monotonic() - start, 1), flush=True)
    projection = fit(x, t, y, group, hold, rank=a.rank, method=a.method)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    projection.save(a.out, model_id)
    meta = {
        "reader": model_id,
        "projection": sha(a.out),
        "other_trials": task_id,
        "rank": len(projection.singular),
        "method": a.method,
        "bf16": a.bf16,
        "tokenizer": vocab,
        "patients": len(ids),
        "trials": y.shape[-1],
        "auxiliary_rows": digest(ids),
    }
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, round(time.monotonic() - start, 1), flush=True)


def apply(a):
    from .combine_learned import split_axes
    from .history import DEVELOP

    info = json.loads(a.matrix.with_suffix(".json").read_text())
    if sha(a.matrix) != info["projection"]:
        raise ValueError("changed projection matrix")
    basis = Projection.load(a.matrix, info["reader"])
    for grp in a.groups:
        directory = a.out / grp
        directory.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            name = DEVELOP[i] + ".npz"
            dest = directory / name
            with np.load(a.encoded / grp / name, allow_pickle=False) as f:
                if (
                    str(f["model"]) != info["reader"]
                    or bool(f["bf16"]) != info["bf16"]
                    or str(f["group"]) != grp
                ):
                    raise ValueError("wrong input reader or condition")
                rows = f["rows"]
                x = f["learned_sequence"]
            h = basis.transform(x)
            u = basis.transform(x, rotate=False)
            data = {"learned_basis": h, "learned_unrotated": u}
            composition = sha(__file__) + info["projection"]
            if a.local:
                with np.load(a.local / grp / name, allow_pickle=False) as f:
                    np.testing.assert_array_equal(rows, f["rows"])
                    if str(f["group"]) != grp:
                        raise ValueError("wrong local condition")
                    v = f["learned_components"]
                    composition += str(f["model"])
                if not 1 <= a.local_rank <= v.shape[1]:
                    raise ValueError("local rank out of bounds")
                c = split_axes(v[:, : a.local_rank], 4096)
                data.update(
                    learned_fusion=np.column_stack([h, c]), learned_aligned=np.column_stack([u, c])
                )
                composition += str(a.local_rank)
            version = hashlib.sha256(composition.encode()).hexdigest()
            if dest.exists():
                with np.load(dest) as f:
                    np.testing.assert_array_equal(rows, f["rows"])
                    if str(f["model"]) != version or str(f["group"]) != grp:
                        raise ValueError("mismatched cached test")
                continue
            tmp = dest.with_suffix(".tmp")
            with tmp.open("xb") as f:
                np.savez(f, group=grp, model=version, rows=rows, **data)
            tmp.replace(dest)
            print(grp, name, list(data.keys()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    cmds = p.add_subparsers(dest="cmd", required=True)
    one = cmds.add_parser("fit")
    one.add_argument("reader", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    one.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    one.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/other.npz"))
    one.add_argument("--rank", type=int, default=48)
    one.add_argument("--method", choices=["mixture", "fourth"], default="mixture")
    one.add_argument("--bf16", action="store_true")
    one.add_argument("--device", default="cuda")
    one.add_argument("--limit", type=int, default=4096)
    two = cmds.add_parser("apply")
    two.add_argument("matrix", type=Path)
    two.add_argument("encoded", type=Path)
    two.add_argument("out", type=Path)
    two.add_argument("indices", nargs="+", type=int, choices=range(6))
    two.add_argument(
        "--groups", nargs="+", choices=["indirect", "develop"], default=["develop", "indirect"]
    )
    two.add_argument("--local", type=Path)
    two.add_argument("--local-rank", type=int, default=64)
    args = p.parse_args()
    (prepare if args.cmd == "fit" else apply)(args)
