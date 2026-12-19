"""Hold two encoders fixed and vary the historical exposure for choosing their axes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.learned_axes import limited, task_orientation
from oci.note_learning.directions import Projection

from . import align_readers as align
from . import orientation_budget, reader_archive
from .confirm_models import digest
from .event_train import trials
from .extra_panel import put
from .raw_histories import split
from .reader_features import save
from .series_fit import partitions

ENCODERS = ("base", "cold")
WIDTH = 128
BLOCKS = 2
BUDGETS = (1, 8, 128)
PENALTIES = (0.15, 0.12, 0.1, 0.075, 0.05, 0.025)
SEED = 7580081


def designs(group, reference, total, *, seed=SEED, width=WIDTH, blocks=BLOCKS):
    """Separate trial subsets and balanced, nested subsets of their observations."""
    if (
        total < blocks * width
        or group.shape != reference.shape
        or min(width, blocks) < 1
    ):
        raise ValueError("invalid design")
    perm = np.random.default_rng(seed).permutation(total)
    for j in range(blocks):
        ranks = orientation_budget.allocation(
            group, reference, width, seed=seed + j + 1
        )
        yield perm[j * width : (j + 1) * width], ranks


def mask(a, y, subset, alloc, budget):
    """Return just the allocated outcomes. All other entries are NaN."""
    if (
        a.ndim != 2
        or a.shape != y.shape
        or alloc.shape != (len(y), len(subset))
        or budget < 1
        or budget > len(subset)
        or len(np.unique(subset)) != len(subset)
        or np.min(subset) < 0
        or np.max(subset) >= a.shape[1]
    ):
        raise ValueError("invalid allocation")
    use = alloc < budget
    if not np.all(use.sum(1) == budget):
        raise ValueError("unequal observations")
    i, k = np.nonzero(use)
    outputs = []
    for source in (a, y):
        seen = np.full(use.shape, np.nan)
        seen[i, k] = source[i, subset[k]]
        outputs.append(seen)
    return tuple(outputs)


def learn(priors, assigned, y, reference, *, count=80, penalties=PENALTIES):
    """Fit a full-width map under a common penalty, without downstream scores."""
    for penalty in penalties:
        models = {}
        diag = {}
        for tag, history in priors.items():
            try:
                models[tag], diag[tag] = history.from_observations(
                    assigned[~reference],
                    y[~reference],
                    assigned[reference],
                    y[reference],
                    count=count,
                    penalty=penalty,
                )
            except ValueError as e:
                if "no reproducible directions" in str(e):
                    break
                raise
        if len(models) == len(priors) and all(
            x["directions"] == count for x in diag.values()
        ):
            return models, {"penalty": float(penalty), "fits": diag}
    raise ValueError("no common penalty supplied the required width")


def identifier(j, budget, kind):
    return f"view_exposure_{kind}_{j}_{budget}"


def fit(a):
    start = time.perf_counter()
    cohorts = split(a.root, "auxiliary")
    ids, site, refs, _, _ = partitions(cohorts)
    ref = np.zeros(len(site), bool)
    ref[refs] = True
    original = json.loads((a.home / "aligned" / "trial" / "summary.json").read_text())
    sha = digest(a.panel)
    if sha != original["panel"] or original["count"] != 80:
        raise ValueError("not the fixed comparison panel")
    assigned, y = trials(a.panel, np.sort(ids), ids)
    if assigned.shape != (84945, 1536) or y.shape != assigned.shape:
        raise ValueError("wrong panel")
    inputs = {}
    priors = {}
    details = {}
    for tag in ENCODERS:
        network = align.paths(a, tag) / "best.pt"
        status = json.loads(network.with_suffix(".json").read_text())
        extra = status.get("supplement") or {}
        if sha in {status.get("trials"), extra.get("trials")} or (
            tag == "cold" and (extra or status.get("trials"))
        ):
            raise ValueError("overlap with reader training or unexpected labels")
        archive = a.archive / (align.KEYS[tag] + ".npz")
        inputs[tag] = {"reader": digest(network), "person_vectors": digest(archive)}
        if any(v != original["readers"][tag][k] for k, v in inputs[tag].items()):
            raise ValueError("reader differs")
        x = reader_archive.checked(
            archive, reader_archive.identity(cohorts, a.data, network), ids
        )
        priors[tag] = limited.History.prepare(x[~ref], site[~ref])
    a.out.mkdir(parents=True, exist_ok=True)
    maps = {}
    for j, (subset, alloc) in enumerate(designs(site, ref, assigned.shape[1])):
        for b in BUDGETS:
            assigned_b, y_b = mask(assigned, y, subset, alloc, b)
            fitted, diag = learn(priors, assigned_b, y_b, ref)
            details[f"{j}_{b}"] = {
                **diag,
                "columns": subset.tolist(),
                "records": int(np.isfinite(assigned_b).sum()),
            }
            for tag, model in fitted.items():
                name = identifier(j, b, tag)
                path = a.out / (name + ".npz")
                model.save(path, inputs[tag]["reader"])
                maps[name] = {"reader": tag, "digest": digest(path)}
            print(
                j,
                b,
                diag["penalty"],
                diag["fits"]["base"]["minimum"],
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    put(
        a.out / "summary.json",
        {
            "seed": SEED,
            "knowledge": inputs,
            "panel": sha,
            "maps": maps,
            "design": details,
            "script": digest(Path(__file__)),
            "encoder": digest(Path(limited.__file__)),
            "basis": digest(Path(task_orientation.__file__)),
        },
    )


def export(a):
    file = a.out / "summary.json"
    spec = json.loads(file.read_text())
    if spec["script"] != digest(Path(__file__)):
        raise ValueError("source mismatch")
    for key, rows in split(a.root, "develop"):
        inputs = {}
        meta = {"summary": digest(file)}
        for encoder in ENCODERS:
            path = align.paths(a, encoder) / "values" / "develop" / (key + ".npz")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                expected = (
                    str(f["model"])
                    if encoder == "base"
                    else json.loads(str(f["identity"]))["reader"]["net"]
                )
                if (
                    expected != spec["knowledge"][encoder]["reader"]
                    or str(f["group"]) != "develop"
                ):
                    raise ValueError("different patients or reader")
                inputs[encoder] = f[
                    "learned_sequence" if encoder == "base" else "view_latent"
                ]
            meta[encoder] = digest(path)
        values = {}
        for name, b in spec["maps"].items():
            model = a.out / (name + ".npz")
            encoder = b["reader"]
            if digest(model) != b["digest"]:
                raise ValueError("changed projection")
            matrix = Projection.load(model, spec["knowledge"][encoder]["reader"])
            values[name] = matrix.transform(inputs[encoder]).astype(np.float32)
        save(
            a.out / "values" / "develop" / (key + ".npz"), meta, rows, "develop", values
        )
        print(key, len(values), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("fit", "export"))
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--original", type=Path, default=Path("lab/neural/parallel"))
    p.add_argument("--archive", type=Path, default=Path("lab/reader_work/fixed_text"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--panel", type=Path, default=Path("lab/chart_tasks/other.npz"))
    config = p.parse_args()
    if config.action == "fit":
        fit(config)
    else:
        export(config)
