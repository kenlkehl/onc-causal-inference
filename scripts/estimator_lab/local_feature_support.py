"""Nested clinical record study of the stability of local language directions.

Outside the model we can vary the size of the study and compare predictions
on the same people. No assignments or outcomes are read during language
adaptation. The two shared encoders stay fixed to isolate the local reader.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.special import expit

from oci.estimator_lab import network
from oci.estimator_lab.pseudo import working_response
from oci.estimator_lab.study import ENDPOINTS, Study
from oci.note_learning import inference, measurement
from oci.note_learning.records import Histories
from oci.note_learning.segments import Segments
from oci.note_learning.usage import LocalStudy, Usage
from oci.representation_lab import local_support as support
from oci.representation_lab import tensor_arms

from . import (
    clean_panel,
    device_subgroups,
    extra_panel,
    metrics,
    novelty,
    numeric_replay,
    reader_eval,
    reader_panel,
)
from .confirm_models import digest
from .development import Example
from .history import DEVELOP
from .transport_eval import PROJECTION
from .transport_features import SHA

SIZES = (80, 256, 1024)
N = clean_panel.N
Q = 512
DEVICES = ("cpu", "cuda")
LAWS = ("null", "new", "labs", "timing", "mixed", "rare")
POLICIES = support.OPTIONS


def papers(a):
    return (a.work / "recorded/develop", a.work / "whole/pfn/values/develop")


def protocol(a):
    root = a.models / "learned_history_large"
    model = root / "model.json"
    reg = root / "regression.npz"
    if digest(model) != SHA["large"] or digest(reg) != PROJECTION:
        raise ValueError("expected the original history learner")
    files = (
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                support,
                clean_panel,
                device_subgroups,
                extra_panel,
                metrics,
                novelty,
                numeric_replay,
                reader_panel,
                tensor_arms,
            )
        ),
        *sorted(Path(inference.__file__).parent.glob("*.py")),
        *sorted(Path(network.__file__).parent.glob("*.py")),
    )
    resources = [
        path
        for site in DEVELOP
        for path in (
            a.documents / site / "records.npz",
            a.documents / site / "tokens.bin",
            *(folder / (site + ".npz") for folder in papers(a)),
            Path("lab/clean") / (site + ".npz"),
        )
    ]
    resources.extend(
        (
            Path("lab/rich_arrays/train/documented.fp64.npy"),
            Path("lab/rich_arrays/manifest.json"),
        )
    )
    spec = {
        "code": reader_eval.file_sha(files),
        "inputs": {str(path): digest(path) for path in resources},
        "model": digest(model),
        "regression": PROJECTION,
        "n": list(SIZES),
        "q": Q,
        "limit": support.MAX_LOSS,
        "devices": list(DEVICES),
        "rules": list(POLICIES),
        "laws": list(LAWS),
        "solver": a.device,
    }
    key = extra_panel.checksum(spec)
    dest = a.out / "protocol.json"
    if not dest.exists() and not a.frozen:
        a.out.mkdir(exist_ok=True, parents=True)
        extra_panel.put(dest, spec)
    if (a.frozen and a.frozen != key) or json.loads(dest.read_text()) != spec:
        raise ValueError("different study inputs")
    return key


def review(z, site, n, device, method):
    width = z.shape[1]
    mask = support.select(z[:n], method)
    peak, eff = support.concentration(z[:n])
    return {
        "cohort": site,
        "n": n,
        "device": device,
        "method": method,
        "columns": width,
        "kept": int(mask.sum()),
        "excluded": int((~mask).sum()),
        "largest": float(peak.max()),
        "typical": float(np.median(peak)),
        "minimum_support": float(eff.min()),
        "median_support": float(np.median(eff)),
        "under_ten": int((eff < 10.0).sum()),
        "above_half": int((peak > 0.50).sum()),
    }


def markers(a, i):
    site = DEVELOP[i]
    views, _ = reader_panel.load(i, papers(a))
    with np.load(papers(a)[0] / (site + ".npz"), allow_pickle=False) as f:
        order = f["rows"]
    np.testing.assert_array_equal(views["view_large"][:, 80:], views["view_local"])
    np.testing.assert_array_equal(views["view_large"][:, :80], views["view_shared"])
    shared = views["view_shared"]
    numeric = views["view_pfn"]
    if (
        len(order) != N + Q
        or shared.shape != numeric.shape
        or shared.shape != (len(order), 80)
    ):
        raise ValueError("unmatched study matrices")
    return order, views["view_local"], shared, numeric


@torch.no_grad()
def adapt(prior, reference, stats, tokens, train, query, device):
    vec = measurement.units(tokens).astype(np.int64)
    x = torch.as_tensor(train, device=device)
    test = torch.as_tensor(query, device=device)
    back = torch.as_tensor(reference.stats(vec), device=device)
    local = LocalStudy.context(x, torch.as_tensor(vec, device=device), back)
    values = {}
    for rule, rank in (
        ("original", min(stats["local_rank"], len(x) - 1)),
        ("compact", support.rank_limit(stats["local_rank"], len(x))),
    ):
        space = local.project(prior, x, rank=rank, power=stats["power"])
        values[rule] = np.vstack(
            (space.apply(x).cpu().numpy(), space.apply(test).cpu().numpy())
        )
    return values


def prepare(a, i, n, reader, docs, order):
    site = DEVELOP[i]
    marker = a.out / "features" / site / f"{n}.json"
    path = marker.with_suffix(".npz")
    if marker.exists():
        verify(a, i, n)
        return
    train = docs.subset(order[:n])
    test = docs.subset(order[N:])
    if not np.all(np.diff(train.patient) > 0):
        raise ValueError("expected histories in all training records")
    tokens = Segments.fit(train, reader.sequence.config.vocab)
    raw = measurement.Measurement.transform(tokens, train).values()
    other = measurement.Measurement.transform(tokens, test).values()
    root = a.models / "learned_history_large"
    spec = json.loads((root / "model.json").read_text())
    if spec.get("local_method", "rotation") != "rotation":
        raise ValueError("wrong local reader")
    arrays = {}
    for device in DEVICES:
        prior, _ = Usage.load(root / "utility.pt", device=device)
        values = adapt(prior, reader.reference, spec, tokens, raw, other, device)
        for name, x in values.items():
            arrays[device + "_" + name] = x
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    reader_eval.write(
        marker, {"version": a.frozen, "cohort": site, "n": n, "features": digest(path)}
    )
    verify(a, i, n)


def verify(a, i, n):
    site = DEVELOP[i]
    file = a.out / "features" / site / f"{n}.npz"
    code = digest(file)
    if json.loads(file.with_suffix(".json").read_text()) != {
        "version": a.frozen,
        "cohort": site,
        "n": n,
        "features": code,
    }:
        raise ValueError("wrong feature archive")
    with np.load(file, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    if set(arrays) != {d + "_" + k for d in DEVICES for k in ("original", "compact")}:
        raise ValueError("missing reader")
    for key, x in arrays.items():
        upper = support.rank_limit(64, n) if key.endswith("compact") else min(n - 1, 64)
        if (
            x.ndim != 2
            or x.shape[0] != n + Q
            or not 0 < x.shape[1] <= upper
            or not np.isfinite(x[:n]).all()
            or np.isinf(x).any()
        ):
            raise ValueError("incorrect language matrix")
    return arrays, code


def assemble(shared, numeric, local, n, method):
    use = np.r_[np.arange(n), N + np.arange(Q)]
    mask = support.select(local[:n], method)
    return np.column_stack((shared[use], local[:, mask], numeric[use]))


def panel(a, i, n):
    order, _, shared, numeric = markers(a, i)
    arrays, key = verify(a, i, n)
    named = {}
    for device in DEVICES:
        for m in POLICIES:
            local = arrays[device + ("_compact" if m == "compact" else "_original")]
            named[device + "_" + m] = assemble(shared, numeric, local, n, m)
    if len(order) != N + Q:
        raise ValueError("mismatched patient set")
    return named, key


def create_study(a, i):
    site = DEVELOP[i]
    rows, _, _, _ = markers(a, i)
    root = a.models / "learned_history_large"
    reader = inference.load(root).reader
    docs, ids = Histories.load(
        a.documents / site, digest(root / "tokenizer.json"), "develop"
    )
    order = numeric_replay.positions(ids, rows)
    for n in SIZES:
        prepare(a, i, n, reader, docs, order)
        print("features", site, n, flush=True)


def uncommon(raw, i):
    """Evaluation-only binary characteristic, chosen without consulting any prediction."""
    rng = np.random.default_rng([1082871, i])
    options = []
    for v in raw.T:
        z = v[:N]
        if (
            np.isin(z, [0.0, 1.0]).all()
            and 0.035 <= min(z.mean(), 1.0 - z.mean()) <= 0.12
        ):
            options.append(v == float(z.mean() < 0.5))
    if not options:
        raise ValueError("no eligible baseline characteristic")
    return options[rng.integers(len(options))]


def rare_cases(raw, names, i):
    g = uncommon(raw, i)
    gen = np.random.default_rng([5450341, i])
    cols = [raw[:, names.index(key)] for key in ("age", "hemoglobin", "note_count_180")]
    terms = []
    for x in cols:
        fit = x[:N]
        z = np.where(np.isfinite(x), x, np.nanmean(fit))
        terms.append(((z - np.nanmean(fit)) / np.nanstd(fit)).clip(-3.0, 3.0))
    age, lab, visits = terms
    sign = 1.0 if i % 2 == 0 else -1.0
    level = gen.uniform(-1.0, 1.0) + 0.44 * age - 0.51 * lab + 0.34 * visits + 0.6 * g
    p = expit(
        gen.uniform(-0.75, 0.75) + 0.4 * age - 0.3 * lab + 0.34 * visits + 0.9 * g
    )
    treated = gen.random(N) < p[:N]
    idx = np.arange(N), treated.astype(int)
    for ot in ENDPOINTS:
        ev = None
        hor = None
        unit = 1.0
        if ot == "binary":
            means = expit(
                level[:, None] + 2.2 * sign * g[:, None] * np.array([-0.5, 0.5])
            )
            y = (gen.random(N) < means[idx]).astype(float)
        elif ot == "continuous":
            unit = gen.uniform(0.8, 2.4)
            means = unit * (
                level[:, None] + 1.4 * sign * g[:, None] * np.array([-0.5, 0.5])
            )
            y = means[idx] + unit * gen.standard_normal(N)
        else:
            hor = unit = float(gen.choice([270.0, 730.0, 1825.0]))
            scale = np.exp(
                -0.7 * level[:, None] + 1.35 * sign * g[:, None] * np.array([-0.5, 0.5])
            )
            means = -hor * scale * np.expm1(-1.0 / scale)
            event = gen.exponential(size=N) * scale[idx]
            ev = (event <= 1.0).astype(float)
            y = hor * np.minimum(1.0, event)
        dummy = np.zeros((len(g), 1))
        study = Study(dummy[:N], treated, y, dummy[N:], ot, ev, hor)
        yield Example(study, means[N:], unit, {"law": "rare", "ot": ot}), g


def cases(i):
    raw, names, _ = clean_panel.inputs(i)

    def read(j):
        if j != i:
            raise ValueError("wrong cohort")
        return raw, names, {"placeholder": np.zeros((len(raw), 1))}

    for ex in clean_panel.studies(i, ("placeholder",), reader=read):
        yield ex, None
    yield from rare_cases(raw, names, i)


def make(s, z, n):
    return Study(
        z[:n],
        s.a[:n],
        s.y[:n],
        z[n:],
        s.outcome,
        None if s.event is None else s.event[:n],
        s.horizon,
    )


def allowed(s, n):
    if min(int(s.a[:n].sum()), int(n - s.a[:n].sum())) < 5:
        return False
    empty = np.zeros((n + len(s.query), 1))
    return all(working_response(make(s, empty, n))[1])


def infer(inputs, s, n, model, predict=extra_panel.predict):
    """Receive only factual information used by every candidate fit."""
    cache = {}
    predictions = {}
    for key, x in inputs.items():
        if x.shape[0] != s.n + len(s.query) or n != s.n:
            raise ValueError("unexpected history counts")
        signature = (x.shape, x.tobytes())
        if signature not in cache:
            cache[signature] = predict(make(s, x, n), model)
        predictions[key] = cache[signature]
    return predictions


def measure(i, n, ex, g, arrays, w):
    study = make(ex.study, np.zeros((n + Q, 1)), n)
    forecasts = infer(arrays, study, n, w)
    scores = {}
    rare = {}
    for key, val in forecasts.items():
        scores[key] = metrics.score(val, ex)
        if g is not None:
            use = g[N:]
            effect = ex.target[:, 1] - ex.target[:, 0]
            estimate = val[:, 1] - val[:, 0]
            if not use.any() or np.max(np.abs(effect[~use])) > 1.0e-9:
                raise ValueError("invalid rare effect")
            rare[key] = {
                "context_prevalence": float(g[:n].mean()),
                "query_prevalence": float(use.mean()),
                "group_error": float(
                    np.mean(((estimate[use] - effect[use]) / ex.unit) ** 2)
                ),
                "other_error": float(
                    np.mean(((estimate[~use] - effect[~use]) / ex.unit) ** 2)
                ),
                "magnitude": float(np.mean(np.abs(effect[use])) / ex.unit),
            }
    shifts = {}
    for k in POLICIES:
        diff = (forecasts["cuda_" + k] - forecasts["cpu_" + k]) / ex.unit
        contrast = diff[:, 1] - diff[:, 0]
        shifts[k] = {
            "arm": float(np.mean(diff**2)),
            "cate": float(np.mean(contrast**2)),
            "avg": float(contrast.mean() ** 2),
            "absolute": float(abs(contrast).max()),
        }
    return {"scores": scores, "shifts": shifts, "rare": rare}


def identifier(a, i, n, ex, key):
    law = ex.labels["law"]
    ot = ex.study.outcome
    path = a.out / "cases" / DEVELOP[i] / str(n) / f"{law}_{ot}.json"
    meta = {
        "cohort": DEVELOP[i],
        "law": law,
        "n": n,
        "ot": ot,
        "version": a.frozen,
        "inputs": key,
        "draw": metrics.fingerprint(ex),
        "supported": bool(allowed(ex.study, n)),
    }
    return path, meta


def check(record, expected):
    if record["labels"] != expected:
        raise ValueError("different observations")
    if not expected["supported"]:
        if set(record) != {"labels"}:
            raise ValueError("unsupported follow-up submitted")
        return
    methods = {a + "_" + k for a in DEVICES for k in POLICIES}
    if (
        set(record["scores"]) != methods
        or set(record["shifts"]) != set(POLICIES)
        or set(record["rare"]) != (methods if expected["law"] == "rare" else set())
    ):
        raise ValueError("unmatched model outputs")
    for name in ("scores", "shifts", "rare"):
        if any(not np.isfinite(list(v.values())).all() for v in record[name].values()):
            raise ValueError("undefined summary")
    if any(x != 0.0 for x in record["shifts"]["shared"].values()):
        raise ValueError("identical inputs should not disagree")


def run(a):
    w = network.load(a.models / "learned_history_large" / "regression.npz")
    start = monotonic()
    for i in a.indices:
        create_study(a, i)
        tasks = list(cases(i))
        for n in SIZES:
            data, key = panel(a, i, n)
            for ex, g in tasks:
                dest, label = identifier(a, i, n, ex, key)
                if dest.exists():
                    check(json.loads(dest.read_text()), label)
                    continue
                result = {"labels": label}
                if label["supported"]:
                    result.update(measure(i, n, ex, g, data, w))
                check(result, label)
                reader_eval.write(dest, result)
                print(
                    i,
                    n,
                    ex.labels["law"],
                    ex.study.outcome,
                    round(monotonic() - start, 2),
                    flush=True,
                )


def report(a):
    import pandas as pd

    folder = a.out / "summary"
    folder.mkdir(exist_ok=True)
    coverage = []
    shifts = []
    quality = []
    influence = []
    rare = []
    for i, site in enumerate(DEVELOP):
        _, z, _, _ = markers(a, i)
        influence.append(review(z, site, N, "archived", "guarded"))
        tasks = list(cases(i))
        if {(ex.labels["law"], ex.study.outcome) for ex, _ in tasks} != {
            (u, v) for u in LAWS for v in ENDPOINTS
        }:
            raise ValueError("missing scenario")
        for n in SIZES:
            features, key = verify(a, i, n)
            for dev in DEVICES:
                for m in ("guarded", "compact"):
                    basis = "original" if m == "guarded" else "compact"
                    influence.append(
                        review(features[dev + "_" + basis], site, n, dev, m)
                    )
            for ex, _ in tasks:
                dest, label = identifier(a, i, n, ex, key)
                record = json.loads(dest.read_text())
                check(record, label)
                tags = {k: label[k] for k in ("cohort", "n", "law", "ot")}
                coverage.append({**tags, "supported": int(label["supported"])})
                if not label["supported"]:
                    continue
                for k, v in record["scores"].items():
                    device, method = k.split("_")
                    meta = {**tags, "device": device, "method": method}
                    quality.append({**meta, **v})
                    if k in record["rare"]:
                        rare.append({**meta, **record["rare"][k]})
                for k, v in record["shifts"].items():
                    shifts.append({**tags, "method": k, **v})
    pd.DataFrame(influence).to_csv(folder / "concentration.csv", index=False)
    pd.DataFrame(coverage).to_csv(folder / "coverage.csv", index=False)
    fp = pd.DataFrame(quality)
    for name, terms in (("overall", []), ("cohort", ["cohort"]), ("law", ["law"])):
        metrics.summary(fp, ["ot", "n", "device", "method", *terms]).to_csv(
            folder / (name + ".csv"), index=False
        )
    draws = []
    for (ot, n, m), block in pd.DataFrame(shifts).groupby(["ot", "n", "method"]):
        scale = 1.0 if ot == "continuous" else 100.0
        draws.append(
            {
                "ot": ot,
                "n": n,
                "method": m,
                "cases": len(block),
                "maximum": scale * block.absolute.max(),
                **{k: scale * np.sqrt(block[k].mean()) for k in ("arm", "cate", "avg")},
            }
        )
    pd.DataFrame(draws).to_csv(folder / "agreement.csv", index=False)
    groups = []
    for (ot, n, device, m), block in pd.DataFrame(rare).groupby(
        ["ot", "n", "device", "method"]
    ):
        scale = 1.0 if ot == "continuous" else 100.0
        groups.append(
            {
                "ot": ot,
                "n": n,
                "device": device,
                "method": m,
                "cases": len(block),
                "prevalence": block.query_prevalence.mean(),
                "magnitude": scale * block.magnitude.mean(),
                "group_error": scale * np.sqrt(block.group_error.mean()),
                "other_error": scale * np.sqrt(block.other_error.mean()),
            }
        )
    pd.DataFrame(groups).to_csv(folder / "rare.csv", index=False)
    print(
        "conditions",
        len(coverage),
        len(quality) // (len(POLICIES) * len(DEVICES)),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--documents", type=Path, default=Path("lab/raw_notes/develop"))
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen")
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    stamp = protocol(args)
    if not args.frozen:
        if args.indices or args.report:
            p.error("lock before studying")
        print(stamp)
    elif bool(args.indices) == args.report:
        p.error("run studies or summarize")
    elif args.report:
        report(args)
    else:
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(0.13)
        with device_subgroups.isolated_solver(args.device):
            run(args)
