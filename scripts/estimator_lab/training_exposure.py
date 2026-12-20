"""How much randomized outcome supervision does a text encoder need?

The prepare command reduces a historical bank to a fixed observation budget.
Only the resulting sparse rows and the pretreatment token sequences reach fit.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.full_text import (
    Architecture,
    OutcomeReader,
    SequenceStore,
    batches,
)
from oci.note_learning.records import Histories

from . import paired_histories, raw_histories, reader_features
from .confirm_models import digest
from .sequence_trials import digest as patients
from .series_fit import partitions

TASKS = 64
BUDGETS = (1, 8, TASKS)


def allocation(site, seed):
    """Balance the 1, 8 and 64 prefixes in each site without reading outcomes."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(site), TASKS), dtype=np.int64)
    offset = np.arange(TASKS).reshape(8, 8).T.ravel()
    for i in np.unique(site):
        idx = rng.permutation(np.flatnonzero(site == i))
        for left in range(0, len(idx), TASKS):
            rows = idx[left : left + TASKS]
            # Every eight consecutive starts complete a full first octet.
            ix = (np.arange(len(rows))[:, None] + offset) % TASKS
            out[rows] = rng.permutation(TASKS)[ix]
    return out


def population(a):
    groups = raw_histories.split(a.root, "auxiliary")
    ids, site, _, tr, va = partitions(groups)
    return groups, ids, site, tr, va


def prepare(a):
    _, ids, site, tr, va = population(a)
    ordered = np.sort(ids)
    with np.load(a.bank, allow_pickle=False) as f:
        if set(f.files) != {"identity", "treatment", "response"} or str(
            f["identity"]
        ) != patients(ordered):
            raise ValueError("expected a historical factual trial bank")
        t, y = f["treatment"], f["response"]
    if (
        t.shape != y.shape
        or len(y) != len(ids)
        or y.ndim != 2
        or y.shape[1] < 2 * TASKS
    ):
        raise ValueError("misaligned trials")
    blocks = (
        np.random.default_rng(303624)
        .permutation(y.shape[1])[: 2 * TASKS]
        .reshape(2, TASKS)
    )
    sampled = np.r_[tr, va]
    loc = np.searchsorted(ordered, ids[sampled])[:, None]
    a.out.mkdir(exist_ok=True, parents=True)
    for b, bank in enumerate(blocks):
        sequence = np.concatenate(
            [allocation(site[rows], [402910, b, i]) for i, rows in enumerate((tr, va))]
        )
        for k in BUDGETS:
            q = sequence[:, :k]
            fields = {
                "rows": ids[sampled],
                "columns": bank,
                "task": q,
                "treatment": t[loc, bank[q]],
                "response": y[loc, bank[q]],
            }
            path = a.out / f"observed_{b}_{k}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as old:
                    if set(old.files) != set(fields):
                        raise ValueError("wrong sparse observation format")
                    for key, data in fields.items():
                        np.testing.assert_array_equal(data, old[key])
            else:
                with path.open("xb") as f:
                    np.savez(f, **fields)
            print(path.name, digest(path), len(tr) * k, len(va) * k, flush=True)


def groups(site, q, arm):
    if (
        site.shape != (len(q),)
        or q.ndim != 2
        or q.shape != arm.shape
        or q.dtype.kind not in "iu"
        or q.min() < 0
        or q.max() >= TASKS
        or not np.isin(arm, [0, 1]).all()
        or (np.diff(np.sort(q, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("invalid historical assignment")
    return (2 * (site[:, None] * TASKS + q) + arm).astype(np.int64).ravel()


def centered(idx, y):
    count = np.bincount(idx)[idx]
    return (y.ravel() - np.bincount(idx, weights=y.ravel())[idx] / count).reshape(
        y.shape
    ), count.reshape(y.shape)


def outcomes(site, q, arm, y):
    """Scale on training data. Subtract other patients' outcomes in each cell."""
    if y.shape != q.shape or not np.isfinite(y).all():
        raise ValueError("invalid response")
    idx = groups(site, q, arm)
    n = np.bincount(q.ravel(), minlength=TASKS)
    if (n < 2).any():
        raise ValueError("too few observations per question")
    z, _ = centered(q.ravel(), y)
    scale = np.sqrt(np.bincount(q.ravel(), weights=z.ravel() ** 2) / n)
    if scale.min() < 1.0e-8:
        raise ValueError("no historical variation")
    z, count = centered(idx, y / scale[q])
    return scale, z * count / np.maximum(1, count - 1), count > 1


def validation(site, q, arm, truth, output):
    """Unbiased within-cell loss differences for fixed forecasts on fresh rows."""
    idx = groups(site, q, arm)
    y, count = centered(idx, truth)
    pred, _ = centered(idx, output)
    if not np.isfinite(output).all() or not (count > 1).any():
        raise ValueError("validation needs comparable outcomes")
    loss = (pred**2 - 2 * pred * y) * count / np.maximum(1, count - 1)
    return float(loss[count > 1].mean())


def assigned(pred, q, arm):
    return pred[:, 0].gather(1, q) + (arm.float() * 2 - 1) * pred[:, 1].gather(1, q)


def language(a):
    path = a.raw / "tokenizer.json"
    return raw_histories.read_tokenizer(path).get_vocab_size(), digest(path)


def histories(a, samples, tag, token):
    docs, indices, offset = [], [], 0
    for name, rows in samples:
        text, order = Histories.load(a.raw / tag / name, token, tag)
        idx = np.argsort(order)
        np.testing.assert_array_equal(order[idx], np.sort(rows))
        docs.append(text)
        indices.append(offset + idx[np.searchsorted(order[idx], rows)])
        offset += text.n
    return paired_histories.combine(docs), np.concatenate(indices)


def checkpoint(root, model, info):
    path = root / "best.pt"
    tmp = path.with_suffix(".partial")
    torch.save({"weights": model.state_dict(), "info": info}, tmp)
    tmp.replace(path)


def fit(a):
    start = time.monotonic()
    gpu = torch.device(a.device).type == "cuda"
    seed = 879171 + a.block
    torch.manual_seed(seed)
    samples, ids, site, tr, va = population(a)
    use = np.r_[tr, va]
    vocab, token = language(a)
    observed = a.out / f"observed_{a.block}_{a.k}.npz"
    with np.load(observed, allow_pickle=False) as f:
        if (
            set(f.files) != {"rows", "columns", "task", "treatment", "response"}
            or len(np.unique(f["columns"])) != TASKS
        ):
            raise ValueError("only the budgeted factual study may be loaded")
        np.testing.assert_array_equal(ids[use], f["rows"])
        q, arm, y = f["task"], f["treatment"], f["response"].astype(float)
    if (
        q.shape != (len(use), a.k)
        or q.shape != arm.shape
        or q.shape != y.shape
        or not np.isfinite(y).all()
    ):
        raise ValueError("unexpected exposure")
    n = len(tr)
    scale, target, weight = outcomes(site[tr], q[:n], arm[:n], y[:n])
    held = y[n:] / scale[q[n:]]
    assignments = torch.as_tensor(arm, device=a.device)
    questions = torch.as_tensor(q, dtype=torch.long, device=a.device)
    targets = torch.as_tensor(target, dtype=torch.float32, device=a.device)
    valid = torch.as_tensor(weight, device=a.device)
    text, pos = histories(a, samples, "auxiliary", token)
    pos = pos[use]
    store = SequenceStore(text, vocab, device=a.device, cache=gpu)
    del text
    sizes = store.sizes(128)[pos]
    if sizes.min() <= 0:
        raise ValueError("empty training record")
    info = {
        "k": a.k,
        "block": a.block,
        "observed": digest(observed),
        "n": n,
        "valid": len(va),
        "token": token,
        "vocab": vocab,
        "seed": seed,
        "train_patients": patients(ids[tr]),
        "valid_patients": patients(ids[va]),
        "exposures": int(weight.sum()),
        "budget": int(weight.size),
        "epochs": a.epochs,
        "pilot": a.pilot,
    }
    print("loaded", info, round(time.monotonic() - start, 1), flush=True)
    model = OutcomeReader(Architecture(vocab), TASKS).to(a.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0015, betas=(0.9, 0.98), weight_decay=0.05, fused=gpu
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.epochs, eta_min=0.00015
    )
    folder = a.out / f"block_{a.block}_{a.k}"
    folder.mkdir(exist_ok=False)
    rng = np.random.default_rng(seed)
    best = np.inf
    for epoch in range(1, a.epochs + 1):
        model.train()
        for j, ix in enumerate(
            batches(rng.permutation(n), sizes, patients=32, tiles=6144)
        ):
            if a.pilot and j >= a.pilot:
                break
            opt.zero_grad(set_to_none=True)
            patients_batch = store.pack(pos[ix], 128)
            with torch.autocast(store.device.type, dtype=torch.bfloat16, enabled=gpu):
                forecasts = model(patients_batch, limit=6144)
            block = torch.as_tensor(ix, device=a.device)
            predictions = assigned(forecasts, questions[block], assignments[block])
            loss = ((predictions - targets[block]).square() * valid[block]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if j == 0 or (j + 1) % 500 == 0:
                print(
                    "batch",
                    epoch,
                    j + 1,
                    round(loss.item(), 5),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        schedule.step()
        model.eval()
        test = []
        with torch.no_grad():
            for j, ix in enumerate(
                batches(np.arange(n, len(use)), sizes, patients=32, tiles=6144)
            ):
                if a.pilot and j >= a.pilot:
                    break
                with torch.autocast(
                    store.device.type, dtype=torch.bfloat16, enabled=gpu
                ):
                    forecasts = model(store.pack(pos[ix], 128), limit=6144)
                block = torch.as_tensor(ix, device=a.device)
                test.append(assigned(forecasts, questions[block], assignments[block]))
        test = torch.cat(test).cpu().numpy().astype(float)
        end = n + len(test)
        risk = validation(
            site[va[: len(test)]], q[n:end], arm[n:end], held[: len(test)], test
        )
        result = {
            "epoch": epoch,
            "delta": risk,
            "seconds": round(time.monotonic() - start, 2),
            "peak": round(torch.cuda.max_memory_allocated() / 1e9, 3) if gpu else 0.0,
        }
        if risk < best:
            best = risk
            checkpoint(folder, model, {**info, **result})
        with (folder / "progress.jsonl").open("a") as f:
            print(json.dumps(result, allow_nan=False), file=f)
        print(
            "validation",
            epoch,
            risk,
            best,
            result["peak"],
            result["seconds"],
            flush=True,
        )
    (folder / "finished.json").write_text(
        json.dumps({**info, "best": best}, allow_nan=False)
    )


def apply(a):
    if a.pilot:
        raise ValueError("use a complete training run")
    vocab, token = language(a)
    root = a.out / f"block_{a.block}_{a.k}"
    stats = json.loads((root / "finished.json").read_text())
    path = root / "best.pt"
    obj = torch.load(path, map_location="cpu", weights_only=True)
    info = obj["info"]
    if (
        info["pilot"]
        or info["k"] != a.k
        or info["block"] != a.block
        or info["token"] != token
        or info["delta"] != stats["best"]
        or info["epochs"] != a.epochs
        or info["observed"] != digest(a.out / f"observed_{a.block}_{a.k}.npz")
    ):
        raise ValueError("different historical training run")
    torch.manual_seed(info["seed"])
    net = OutcomeReader(Architecture(vocab), TASKS).to(a.device).eval()
    # A matched random network reveals what the architecture alone supplies.
    states = (False, True) if a.k == 1 else (True,)
    with torch.no_grad():
        for trained in states:
            name = f"b{a.block}_k{a.k if trained else 0}"
            if trained:
                net.load_state_dict(obj["weights"])
            for site, ids in raw_histories.split(a.root, "develop"):
                data, ix = histories(a, [(site, ids)], "develop", token)
                seq = SequenceStore(data, vocab, device=a.device)
                h = net.reader.predict(
                    seq, rows=ix, limit=3072, patients=32, bf16=False
                )
                z = net.heads(torch.as_tensor(h, device=a.device)).cpu().numpy()
                reader_features.save(
                    a.out / name / (site + ".npz"),
                    {
                        "training": digest(path) if trained else None,
                        "token": token,
                        "seed": info["seed"],
                    },
                    ids,
                    "develop",
                    {f"view_{name}_scores": z, f"view_{name}_hidden": h},
                )
                print("read", name, site, len(h), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "fit", "apply"])
    p.add_argument("out", type=Path)
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--bank", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--block", type=int, choices=[0, 1], default=0)
    p.add_argument("--k", type=int, choices=BUDGETS, default=1)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.pilot < 0 or args.epochs < 1:
        p.error("invalid exposure study settings")
    if args.command != "prepare" and torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.31)
    {"prepare": prepare, "fit": fit, "apply": apply}[args.command](args)
