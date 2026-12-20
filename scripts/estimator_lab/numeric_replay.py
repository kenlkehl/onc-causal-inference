"""From decoded notes and measurement pairs to treatment predictions.

Replay only one of the six development populations. The learning algorithm
takes just a factual Study at all times. Errors against the treatment
response surfaces are computed after predicting.
"""

import argparse
import json
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.note_learning import inference as history
from oci.note_learning.records import Histories
from oci.representation_lab import number_inference as amounts
from oci.trajectory_learning import inference as series
from oci.trajectory_learning.observations import Records

from . import clean_panel, reader_panel
from .confirm_models import digest
from .history import DEVELOP
from .transport_features import NAMES, SHA

VIEWS = {"text": 224, "combined": 288}
CHANNELS = {
    "shared": (0, 80),
    "local": (80, 144),
    "numbers": (144, 224),
    "series": (224, 288),
}


def positions(source, desired):
    """Translation from the corpus write order to the study order."""
    rows = {j: i for i, j in enumerate(source)}
    if (
        len(rows) != len(source)
        or len(source) != len(desired)
        or set(rows) != set(desired)
    ):
        raise ValueError("require an exact match of unique patients")
    return np.asarray([rows[j] for j in desired], dtype=int)


def unpack(obs):
    data = [{} for _ in range(obs.n)]
    for i, j, d, x in zip(obs.row, obs.channel, obs.day, obs.value, strict=True):
        data[i].setdefault(obs.keys[j], []).append((float(d), float(x)))
    return data


def reference(a):
    key = DEVELOP[a.index]
    path = a.vectors / (key + ".npz")
    with np.load(path) as z:
        used = json.loads(str(z["identity"]))
        rows = z["rows"]
    meta = json.loads((a.numbers / "model.json").read_text())
    if (
        used.get("axes", used.get("map")) != meta["source"]["axes"]
        or used.get("model", meta["source"]["weights"]) != meta["source"]["weights"]
    ):
        raise ValueError("reference uses different training weights or projection")
    views, counts = reader_panel.load(a.index, [a.recorded, a.vectors])
    x = np.column_stack([views[k] for k in ("view_large", "view_pfn", "view_series")])
    if x.shape != (clean_panel.N + 512, 288):
        raise ValueError("require complete development archive")
    return x, rows, counts


def agreement(cache, replay):
    if (
        cache.shape != replay.shape
        or cache.ndim != 2
        or cache.shape[1] != 288
        or not np.array_equal(np.isnan(cache), np.isnan(replay))
    ):
        raise ValueError(
            "historical and runtime inputs disagree in shape or availability"
        )
    rows = []
    for key, (lo, hi) in CHANNELS.items():
        u = cache[:, lo:hi]
        v = replay[:, lo:hi]
        mask = np.isfinite(u)
        if not mask.any() or np.isinf(u).any() or np.isinf(v).any():
            raise ValueError("invalid replay")
        d = v[mask] - u[mask]
        rows.append(
            {
                "channel": key,
                "columns": hi - lo,
                "rms": np.sqrt(np.mean(d**2)),
                "sd": np.std(u[mask]),
                "largest": np.abs(d).max(),
            }
        )
    return rows


def encode(a, rows, regression):
    paths = {k: a.models / NAMES[k] for k in ("large", "numeric")}
    if any(digest(path / "model.json") != SHA[k] for k, path in paths.items()):
        raise ValueError("require the original portable models")
    key = DEVELOP[a.index]
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.33)
    model = history.load(paths["large"], device=a.device)
    codec = model.reader.tokenizer
    model = amounts.attach(
        model, a.numbers, a.backbone, patients=a.patients, block=a.block
    )
    model = series.attach(model, paths["numeric"], device=a.device)
    docs, ids = Histories.load(
        a.documents / key, digest(paths["large"] / "tokenizer.json"), "develop"
    )
    ordered = positions(ids, rows)
    notes = []
    for i in range(0, len(rows), 64):
        notes.extend(
            x["notes"] for x in amounts.decoded(docs, codec, ordered[i : i + 64])
        )
    obs = Records.load(a.events / (key + ".npz"), rows)
    traces = unpack(obs)
    print("Decoded", len(rows), len(docs.dates), len(obs.value), flush=True)
    begin = time.monotonic()
    n = clean_panel.N
    study, info = model.study(
        treatment=regression.a,
        y=regression.y,
        endpoint=regression.outcome,
        notes=notes[:n],
        query_notes=notes[n:],
        series=traces[:n],
        query_series=traces[n:],
    )
    info.update(
        patients=len(rows),
        notes=len(docs.dates),
        observations=len(obs.value),
        device=a.device,
        study_seconds=time.monotonic() - begin,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if torch.device(a.device).type == "cuda":
        info.update(
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            reserved_gpu_bytes=torch.cuda.max_memory_reserved(),
        )
    return np.vstack([study.x, study.query]), info, model.model


def compare(u, v, truth, unit):
    """Quantify sensitivity of the reported predictions and error."""
    if (
        u.shape != v.shape
        or v.shape != truth.shape
        or u.ndim != 2
        or not len(u)
        or u.shape[1] != 2
        or not np.isfinite(unit)
        or unit <= 0
        or not np.isfinite([u, v, truth]).all()
    ):
        raise ValueError("invalid arm predictions")

    def errors(diff):
        x = (diff[:, 1] - diff[:, 0]) / unit
        return {
            "arm": np.mean((diff / unit) ** 2),
            "cate": np.mean(x**2),
            "ate": np.mean(x) ** 2,
        }

    values = {}
    for tag, matrix in (
        ("change", v - u),
        ("reference", u - truth),
        ("runtime", v - truth),
    ):
        values.update({tag + "_" + name: q for name, q in errors(matrix).items()})
    return values


def evaluate(i, model, archive, runtime, *, precision=False):
    if precision:
        from . import reader_precision

        inputs = reader_precision.variants(archive, runtime)
    else:
        inputs = {"archive": archive, "runtime": runtime}

    def reader(index):
        if index != i:
            raise ValueError("wrong population")
        raw, names, _ = clean_panel.inputs(i)
        return raw, names, {"archive": archive}

    n = clean_panel.N
    for ex in clean_panel.studies(i, ("archive",), reader=reader):
        for tag, width in VIEWS.items():

            def predict(data, ex=ex, width=width):
                s = replace(ex.study, x=data[:n, :width], query=data[n:, :width])
                out = network.predict(s, model)
                return np.column_stack([out["mu0"], out["mu1"]])

            outputs = {key: predict(value) for key, value in inputs.items()}
            results = compare(
                outputs["archive"], outputs["runtime"], ex.target, ex.unit
            )
            if precision:
                for name, start, end in (
                    ("shared", "archive", "shared"),
                    ("others", "archive", "others"),
                    ("remain", "shared", "runtime"),
                    ("reverse", "others", "runtime"),
                ):
                    diffs = compare(outputs[start], outputs[end], ex.target, ex.unit)
                    results.update(
                        {
                            name + "_" + k: v
                            for k, v in diffs.items()
                            if k.startswith("change_")
                        }
                    )
            print(tag, ex.labels["law"], ex.study.outcome, flush=True)
            yield {
                "view": tag,
                "ot": ex.study.outcome,
                "law": ex.labels["law"],
                **results,
            }


def run(a):
    import pandas as pd

    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cache, rows, version = reference(a)
    # Only the observed data for the first binary case are needed to
    # construct a valid Study. The reader itself accepts no labels.
    initial = next(clean_panel.studies(a.index, ("large",))).study
    replay, info, model = encode(a, rows, initial)
    info.update(
        cohort=DEVELOP[a.index], archive=version, model=digest(a.numbers / "model.json")
    )
    print(json.dumps(info, default=lambda x: x.item()), flush=True)
    (a.out / "context.json").write_text(
        json.dumps(info, indent=2, default=lambda x: x.item()) + "\n"
    )
    pd.DataFrame(agreement(cache, replay)).to_csv(a.out / "features.csv", index=False)
    if torch.device(a.device).type == "cuda":
        torch.cuda.empty_cache()
    if a.precision:
        from . import reader_precision

        pd.DataFrame(reader_precision.verify(a, rows, cache, replay)).to_csv(
            a.out / "precision.csv", index=False
        )
    result = pd.DataFrame(
        evaluate(a.index, model, cache, replay, precision=bool(a.precision))
    )
    if len(result) != 30 or result.duplicated(["view", "ot", "law"]).any():
        raise ValueError("missing or duplicated comparisons")
    rms = result.drop(columns=["law"]).groupby(["view", "ot"]).mean() ** 0.5
    rms.loc[(slice(None), ["binary", "rmst"]), :] *= 100.0
    rms.to_csv(a.out / "overall.csv")
    print(rms.to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("numbers", type=Path)
    p.add_argument("vectors", type=Path)
    p.add_argument("backbone", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument(
        "--precision",
        type=Path,
        help="Original BF16 development features, for controlled precision checks",
    )
    p.add_argument(
        "--recorded", type=Path, default=Path("lab/reader_work/recorded/develop")
    )
    p.add_argument("--documents", type=Path, default=Path("lab/raw_notes/develop"))
    p.add_argument("--events", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--index", type=int, choices=range(len(DEVELOP)), default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--patients", type=int, default=16)
    p.add_argument("--block", type=int, default=384)
    run(p.parse_args())
