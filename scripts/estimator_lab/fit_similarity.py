"""Train a shared language model to predict similarity of patient responses.

One group of cancer families supplies the training batches, another the
stopping criterion. Neither includes a development or confirmation patient.
A new study needs only its own language and this model.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.similarity import (
    Similarity,
    SimilarityConfig,
    Statistics,
    align,
    trial_targets,
)

from .raw_histories import split
from .sequence_trials import digest


@dataclass
class Group:
    x: torch.Tensor
    profile: torch.Tensor
    units: torch.Tensor
    active: torch.Tensor
    labels: torch.Tensor
    ids: np.ndarray | None = None

    def score(self, model, ix):
        w = model(self.profile, self.units, self.active)
        x = self.x.index_select(0, ix)
        v = (x * w).sum(-1)
        return align(v, self.labels.index_select(0, ix))


def local_targets(assignment, responses, patients, held):
    """One group at a time. Labels from a new trial retain their own scale."""
    if len(np.intersect1d(patients, held)) or len(held) < 2 or not len(patients):
        raise ValueError("overlapping or empty normalization partition")
    ref = torch.from_numpy(responses[held])
    keep = ref.std(0, correction=0) > 1.0e-7
    if not keep.any():
        raise ValueError("no variable normalization responses")
    return trial_targets(
        torch.from_numpy(assignment[patients])[:, keep],
        torch.from_numpy(responses[patients])[:, keep],
        ref[:, keep],
    )


def load(a):
    aux = split(a.root, "auxiliary")
    allowed = np.sort(np.concatenate([v for k, v in aux]))
    with np.load(a.trials, allow_pickle=False) as f:
        local = "populations" in f.files
        labels = {"identity", "treatment", "response"}
        if local:
            labels.add("populations")
            if not np.array_equal(f["populations"], [digest(rows) for _, rows in aux]):
                raise ValueError("local response cohorts differ")
        if set(f.files) != labels or str(f["identity"]) != digest(allowed):
            raise ValueError("trial identity mismatch")
        assignment = f["treatment"]
        y = f["response"]
    sources = a.fit + a.hold
    if (
        len(np.unique(sources)) != len(sources)
        or min(sources) < 0
        or max(sources) >= len(aux)
        or len(y) != len(allowed)
        or assignment.shape != y.shape
    ):
        raise ValueError("overlapping or invalid populations")
    # Pooled studies share normalization rows from training cohorts only.
    # Independent population-specific studies need disjoint reference
    # rows in every population, including each validation population.
    rng = np.random.default_rng(189224)
    rows = np.concatenate(
        [
            rng.permutation(aux[i][1])[: round(0.05 * len(aux[i][1]))]
            for i in (sources if local else a.fit)
        ]
    )
    norm = np.searchsorted(allowed, rows)
    yref = None if local else torch.from_numpy(y[norm])
    train = []
    validation = []
    seen = []
    token = None
    background_sha = None
    start = time.monotonic()
    for i in sources:
        key, eligible = aux[i]
        with np.load(a.data / "auxiliary" / (key + ".npz")) as f:
            ids = f["ids"]
            num = int(f["vocab"])
            if (
                not np.isin(ids, eligible).all()
                or len(np.unique(ids)) != len(ids)
                or str(f["group"]) != "auxiliary"
                or int(f["n"]) != len(ids)
            ):
                raise ValueError("unexpected patient group")
            if token is None:
                token = str(f["sha"])
                vocab = num
            if token != str(f["sha"]) or num != vocab:
                raise ValueError("different vocabularies")
            raw = torch.as_tensor(f["values"], device=a.device)
            units = torch.as_tensor(f["units"].astype(np.int64), device=a.device)
        keep = np.flatnonzero(~np.isin(ids, rows))
        selected = ids[keep]
        if len(selected) < a.batch:
            raise ValueError("batch exceeds cohort size")
        np.testing.assert_array_equal(selected, allowed[np.searchsorted(allowed, selected)])
        seen.append(selected)
        loc = np.searchsorted(allowed, selected)
        if local:
            which = norm[np.isin(allowed[norm], eligible)]
            targets = local_targets(assignment, y, loc, which)
        else:
            targets = trial_targets(
                torch.from_numpy(assignment[loc]), torch.from_numpy(y[loc]), yref
            )
        # Histories from normalization patients contribute to the
        # within-site vocabulary, but their labels never enter a batch.
        reference = None
        if a.background is not None:
            from .population_prior import load as read_reference

            baseline, version = read_reference(a.background, a.fit, token, index=i)
            if background_sha is not None and background_sha != version:
                raise ValueError("background changed")
            background_sha = version
            reference = torch.as_tensor(baseline.stats(units.cpu().numpy()), device=a.device)
        stats = Statistics.fit(raw, units, reference)
        retained = torch.as_tensor(keep, device=a.device)
        x = stats.apply(raw).to(torch.float16).index_select(0, retained).contiguous()
        panel = Group(x, stats.profile, units, stats.active, targets.to(a.device), selected)
        print("loaded", key, len(x), round(time.monotonic() - start, 1), flush=True)
        (train if i in a.fit else validation).append(panel)
        del raw, stats
    if len(np.unique(np.concatenate(seen))) != sum(map(len, seen)):
        raise ValueError("duplicate patients across populations")
    with a.trials.open("rb") as stream:
        trialsha = hashlib.file_digest(stream, "sha256").hexdigest()
    spec = {
        "vocab": vocab,
        "tokenizer": token,
        "trials": trialsha,
        "train_rows": digest(np.concatenate(seen[: len(train)])),
        "valid_rows": digest(np.concatenate(seen[len(train) :])),
        "norm_rows": digest(rows),
        "training": sum(len(s.x) for s in train),
        "valid": sum(len(s.x) for s in validation),
        "reference": len(norm),
        "background_sha": background_sha,
    }
    if local:
        spec["within_population_tasks"] = [s.labels.shape[1] // 2 for s in train + validation]
    return train, validation, spec


@torch.no_grad()
def score(model, validation, batch):
    model.eval()
    values = []
    for group in validation:
        # Use all validation rows in one aligned matrix per group.
        z = torch.arange(len(group.x), device=group.x.device)
        w = model(group.profile, group.units, group.active)
        v = torch.cat([(group.x.index_select(0, ix) * w).sum(-1) for ix in z.split(batch)])
        values.append(align(v, group.labels))
    return torch.stack(values).cpu().numpy()


def save(a, model, spec, step, val):
    args = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    stats = dict(**spec, config=asdict(model.config), controls=args, step=step, held=val.tolist())
    weights = {k: v.cpu() for k, v in model.state_dict().items()}
    tmp = a.out / "best.partial"
    torch.save({"info": stats, "weights": weights}, tmp)
    tmp.replace(a.out / "best.pt")
    (a.out / "best.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


def run(a):
    if a.batch < 4 or min(a.steps, a.evaluate, a.patience) < 1 or not 0 < a.lr < 1:
        raise ValueError("invalid kernel training")
    cuda = torch.device(a.device).type == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.36)
        torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    tr, va, spec = load(a)
    a.out.mkdir(parents=True, exist_ok=False)
    model = Similarity(
        SimilarityConfig(spec["vocab"], a.dim, a.identity, a.dropout, a.background is not None)
    ).to(a.device)
    print("design", spec, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.025, fused=cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps, eta_min=a.lr * 0.1)
    rng = np.random.default_rng(a.seed + 1)
    best = -np.inf
    last = 0
    block = []
    for i in range(a.steps + 1):
        if i:
            model.train()
            panel = tr[rng.integers(len(tr))]
            ix = torch.randperm(len(panel.x), device=a.device)[: a.batch]
            optimizer.zero_grad(set_to_none=True)
            loss = -panel.score(model, ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            schedule.step()
            block.append(-loss.detach())
        if i % a.evaluate == 0 or i == a.steps:
            val = score(model, va, a.batch)
            avg = val.mean()
            training = torch.stack(block).mean().item() if block else 0.0
            block.clear()
            if not np.isfinite(avg + training):
                raise FloatingPointError("unstable similarity learning")
            print(
                "evaluation",
                i,
                "train",
                round(training, 6),
                "held",
                round(avg, 6),
                np.round(val, 6),
                "peak",
                round(torch.cuda.max_memory_allocated() / 1.0e9, 2) if cuda else 0.0,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            if avg > best:
                best = avg
                last = i
                save(a, model, spec, i, val)
            elif i - last >= a.patience * a.evaluate:
                break
    print("selected", last, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--fit", nargs="+", type=int, default=list(range(16)))
    p.add_argument("--hold", nargs="+", type=int, default=list(range(16, 21)))
    p.add_argument("--identity", action="store_true")
    p.add_argument("--background", type=Path)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.002)
    for k, v in {
        "seed": 461359,
        "dim": 48,
        "steps": 2600,
        "evaluate": 100,
        "batch": 192,
        "patience": 6,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    run(p.parse_args())
