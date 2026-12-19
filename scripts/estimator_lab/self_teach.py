"""Train a patient encoder from disjoint histories with no concept labels."""

import argparse
import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.neural import SelfSupervision, Settings
from oci.note_learning.records import Histories

from .raw_histories import read_tokenizer, split


def populations(a):
    root = a.data
    digest = hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest()
    vocab = read_tokenizer(root / "tokenizer.json").get_vocab_size()
    if a.adapt is not None:
        if a.parent is None or a.subset or a.pilot:
            raise ValueError("need an auxiliary reader as starting weights")
        key, ix = split(a.root, a.group)[a.adapt]
        dataset, rows = Histories.load(root / a.group / key, digest, a.group)
        order = np.argsort(rows)
        tr = order[np.searchsorted(rows[order], ix[:4096])]
        np.testing.assert_array_equal(rows[tr], ix[:4096])
        part = dataset.subset(tr)
        elig = np.random.default_rng(78302).permutation(np.flatnonzero(np.diff(part.patient) >= 2))
        held = max(round(0.08 * len(elig)), a.batch)
        if held + a.batch > len(elig):
            raise ValueError("not enough training notes")
        return digest, vocab, [(key, part, elig[held:], elig[:held])]
    if a.parent is not None:
        raise ValueError("use --adapt for context-specific study updates")
    expected = split(a.root, "auxiliary")
    if a.subset:
        expected = [v for v in expected if v[0] in a.subset]
        if len(expected) != len(a.subset) or a.pilot:
            raise ValueError("provide exact auxiliary names or a pilot count")
    members = []
    rng = np.random.default_rng(78302)
    for name, indices in expected:
        folder = root / "auxiliary" / name
        if a.pilot and (not (folder / "records.npz").exists() or len(members) >= a.pilot):
            continue
        corpus, ids = Histories.load(folder, digest, "auxiliary")
        np.testing.assert_array_equal(np.sort(ids), np.sort(indices))
        idx = rng.permutation(np.flatnonzero(np.diff(corpus.patient) >= 2))
        held = max(round(0.08 * len(idx)), a.batch)
        if held + a.batch > len(idx):
            raise ValueError("not enough histories in a population")
        members.append((name, corpus, idx[held:], idx[:held]))
    if not members:
        raise ValueError("no auxiliary patients")
    return digest, vocab, members


class Groups:
    def __init__(self, people, rng, batch, note, length):
        self.people = people
        self.rng = rng
        self.batch = batch
        self.note = note
        self.length = length
        self.sizes = np.sqrt([len(x[2]) for x in people])
        self.sizes /= self.sizes.sum()

    def draw(self, validation=None):
        choice = (
            int(self.rng.choice(len(self.people), p=self.sizes))
            if validation is None
            else validation
        )
        _, data, tr, va = self.people[choice]
        ix = self.rng.choice(tr if validation is None else va, self.batch, replace=False)
        return tuple(torch.from_numpy(x) for x in data.batch(self.rng, ix, self.note, self.length))


def evaluate(groups, module, device, steps, seed, objective):
    total = []
    rng = groups.rng
    groups.rng = np.random.default_rng(seed)
    module.eval()
    try:
        with (
            torch.random.fork_rng(devices=[] if device.type == "cpu" else [device.index or 0]),
            torch.no_grad(),
        ):
            torch.manual_seed(seed)
            for j in range(steps):
                batch = groups.draw(j % len(groups.people))
                ids, t = [x.to(device) for x in batch]
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    _, metrics = module(ids, t, **objective)
                total.append(metrics)
        return torch.stack(total).mean(0).cpu().numpy()
    finally:
        groups.rng = rng
        module.train()


def report(key, i, stats, elapsed, tokens):
    print(
        key,
        i,
        "total {:.4f} match {:.4f} acc {:.4f} word {:.4f} masked {:.4f}".format(*tuple(stats)),
        f"seconds {elapsed:.1f} kTok/s {tokens / elapsed / 1.0e3:.1f}",
        flush=True,
    )


def save(model, folder, meta, step, stats, tag="best"):
    # Save only the encoder and its configuration. Never save identifiers,
    # labels, text or minibatch state to a deployable checkpoint.
    state = {k: v.detach().cpu() for k, v in model.reader.state_dict().items()}
    tmp = folder / (tag + ".tmp")
    torch.save(
        {
            "reader": state,
            "settings": dataclasses.asdict(model.reader.config),
            "tokenizer": meta["vocab"],
            "step": step,
        },
        tmp,
    )
    tmp.replace(folder / (tag + ".pt"))
    info = {**meta, "step": step, "validation": stats.tolist()}
    (folder / (tag + ".json")).write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def run(a):
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(a.memory)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("need BF16 training support")
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    sha, vocab, samples = populations(a)
    settings = Settings(vocab, a.dim, a.width, a.layers, a.heads, a.length, a.dropout)
    module = SelfSupervision(settings).to(device)
    parent = None
    if a.parent is not None:
        weights = torch.load(a.parent, map_location="cpu", weights_only=True)
        if weights["tokenizer"] != sha or weights["settings"] != dataclasses.asdict(settings):
            raise ValueError("different vocabulary or architecture")
        module.reader.load_state_dict(weights["reader"], strict=True)
        parent = hashlib.sha256(a.parent.read_bytes()).hexdigest()
    counts = [(name, len(train), len(valid)) for name, _, train, valid in samples]
    directions = sum(p.numel() for p in module.reader.parameters())
    meta = {
        "vocab": sha,
        "parent": parent,
        "train": sum(m for _, m, n in counts),
        "held": sum(n for _, m, n in counts),
        "settings": dataclasses.asdict(settings),
        "controls": {k: v for k, v in vars(a).items() if not isinstance(v, Path)},
        "parameters": directions,
        "populations": counts,
    }
    a.out.mkdir(parents=True, exist_ok=False)
    print(
        "setup",
        directions,
        "parameters",
        len(samples),
        "populations",
        meta["train"],
        meta["held"],
        flush=True,
    )
    opt = torch.optim.AdamW(
        module.parameters(), lr=a.lr, betas=(0.9, 0.97), weight_decay=0.03, fused=cuda
    )
    objective = {
        "matching": a.matching,
        "language": a.language,
        "terms": a.terms,
        "mask_count": a.mask,
    }
    groups = Groups(samples, np.random.default_rng(a.seed), a.batch, a.notes, a.length)
    batch = groups.draw()
    ids, when = [v.to(device) for v in batch]
    ntok = ids.numel()
    val = a.validation or len(samples)
    if a.validate_start:
        init = evaluate(groups, module, device, val, 44100, objective)
        report("eval", 0, init, 0.01, 0)

    def backward():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            loss, meters = module(ids, when, **objective)
        loss.backward()
        return meters

    graph = None
    if cuda and not a.eager:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(3):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            fixed = backward()
    start = time.monotonic()
    best = float("inf")
    track = torch.zeros(5, device=device)
    last = 0
    next_eval = a.interval
    warm = max(1, min(a.warmup, a.steps // 5))
    for step in range(1, a.steps + 1):
        scale = min(1.0, step / warm) * (0.1 + 0.9 * math.cos(0.5 * math.pi * step / a.steps) ** 2)
        opt.param_groups[0]["lr"] = a.lr * scale
        v, t = groups.draw()
        ids.copy_(v, non_blocking=cuda)
        when.copy_(t, non_blocking=cuda)
        if graph is not None:
            graph.replay()
            metrics = fixed
        else:
            metrics = backward()
        grad = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        track.add_(metrics)
        due = step == next_eval or step == a.steps
        if step == 1 or due or step % a.log == 0:
            scores = track.cpu().numpy() / (step - last)
            if not np.isfinite(scores).all() or not torch.isfinite(grad):
                raise FloatingPointError("bad training step")
            report("train", step, scores, time.monotonic() - start, step * ntok)
            track.zero_()
            last = step
        if due:
            stats = evaluate(groups, module, device, val, 44100, objective)
            next_eval = step + a.interval
            report("eval", step, stats, time.monotonic() - start, step * ntok)
            if cuda:
                print("peak", round(torch.cuda.max_memory_allocated() / 1.0e9, 3), flush=True)
            if stats[0] < best:
                save(module, a.out, meta, step, stats)
                best = float(stats[0])
            save(module, a.out, meta, step, stats, "latest")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--subset", nargs="+")
    p.add_argument("--parent", type=Path)
    p.add_argument("--group", choices=("develop", "indirect"), default="develop")
    p.add_argument("--adapt", type=int, choices=range(6))
    p.add_argument("--validate-start", action="store_true")
    for key, default in {
        "seed": 41127,
        "batch": 64,
        "steps": 12000,
        "pilot": 0,
        "notes": 8,
        "layers": 3,
        "length": 128,
        "dim": 128,
        "heads": 4,
        "width": 128,
        "mask": 4,
        "warmup": 400,
        "interval": 500,
        "validation": 0,
        "log": 100,
    }.items():
        p.add_argument("--" + key, type=int, default=default)
    for key, default in {
        "dropout": 0.06,
        "lr": 0.0012,
        "memory": 0.30,
        "matching": 1.0,
        "terms": 0.45,
        "language": 0.15,
    }.items():
        p.add_argument("--" + key, type=float, default=default)
    run(p.parse_args())
