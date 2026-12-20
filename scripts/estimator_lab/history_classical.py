"""Predict using the existing explicit comparators on identically encoded histories.

Fitting never reads any result from the reader experiment. Only the separate
report step can compare forecasts against the true conditional means.
"""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import scipy
import sklearn

from oci.evaluation import cate_baselines, continuous, reference_features, rmst
from oci.tabular_pfn import outcomes
from scripts.pfn_estimator import assignment, classical, prescreen

from . import extra_panel, reader_summary
from . import reader_eval as primary
from . import reader_outputs as archive
from . import reader_replication as repeat

VERSION = "08241537aa7c1a97563df6bc1ef7f8987b0379f98fc5346f6be283553595730a"
REPEAT = "f057956ec8c3ccf53eabe99b6d5058135c9c68cffea6d4fdc6f23e85b309051a"
READERS = ("full", "all")
PHASES = ("first", "second")
# Use the generic serialization format. Its required reference array is
# the arm mean here. The hybrid is scored only via the original archives.
NAMES = ("reference", *classical.METHODS[1:])


def predict(s):
    """Accept only the factual study and the pretreatment features of new patients."""
    values = classical.predict(s.x, s.a, s.y / s.unit, s.event, s.query, s.outcome)
    if set(values) != set(classical.METHODS):
        raise ValueError("incorrect comparator family")
    result = {
        name: values[old] * s.unit
        for name, old in zip(NAMES, classical.METHODS, strict=True)
    }
    for v in result.values():
        if v.shape != (len(s.query), 2) or not np.isfinite(v).all():
            raise ValueError("invalid arm predictions")
        if (
            s.outcome != "continuous"
            and not ((v >= -1.0e-8) & (v <= s.unit + 1.0e-8)).all()
        ):
            raise ValueError("bounded mean outside range")
    return result


def frozen(a):
    out = a.inputs / "evaluation"
    if out.resolve() == a.out.resolve() or out.resolve() in a.out.resolve().parents:
        raise ValueError("supplement must be isolated from the primary archives")
    cfg = SimpleNamespace(
        plan=out / "plan.json",
        out=out,
        root=a.root,
        inputs=a.inputs,
        model=a.model,
        compare_weights=a.inputs / "calibration",
        group_device="cuda",
        retain_predictions=True,
        frozen=VERSION,
        replication=REPEAT,
    )
    spec, samples = primary.check(cfg)
    plan = repeat.settings(cfg, spec)
    if (
        extra_panel.checksum(plan) != REPEAT
        or json.loads((out / "replicate/protocol.json").read_text()) != plan
        or tuple(spec["plan"][k] for k in ("text", "combined")) != READERS
    ):
        raise ValueError("different readers or draws")
    cfg.indices = [
        i for i, v in enumerate(samples) if v[0] in reader_summary.NEW_PATIENTS
    ]
    cfg.repeats = list(range(spec["draws"]))
    if [samples[i][0] for i in cfg.indices] != list(reader_summary.NEW_PATIENTS):
        raise ValueError("unexpected cohorts")
    files = (
        classical,
        prescreen,
        assignment,
        cate_baselines,
        continuous,
        reference_features,
        rmst,
        outcomes,
    )
    settings = {
        "protocols": [VERSION, REPEAT],
        "cohorts": list(reader_summary.NEW_PATIENTS),
        "versions": [np.__version__, scipy.__version__, sklearn.__version__],
        "readers": list(READERS),
        "controls": list(classical.METHODS),
        "settings": cate_baselines.load_baseline_spec()[1],
        "source": primary.file_sha(
            [Path(__file__), *[Path(f.__file__) for f in files]]
        ),
    }
    key = extra_panel.checksum(settings)
    path = a.out / "spec.json"
    if not a.frozen and not path.exists():
        primary.write(path, settings)
    if (a.frozen and key != a.frozen) or json.loads(path.read_text()) != settings:
        raise ValueError("changed comparators")
    return key, cfg, samples, spec, plan


def studies(a, cfg, samples):
    for first, second, site, features, x, y in repeat.designs(cfg, samples):
        for stage, study, source, identity in zip(
            PHASES, (x, y), (first, second), (VERSION, REPEAT), strict=True
        ):
            spec = repeat.stamp(identity, site, study)
            file = (
                a.out
                / stage
                / source.relative_to(
                    cfg.out if stage == "first" else cfg.out / "replicate"
                )
            )
            yield (
                file,
                source,
                study,
                features,
                stage,
                {"protocol": a.frozen, "spec": spec, "draw": stage},
            )


def read(path, meta):
    log = json.loads(path.read_text())
    names = set(READERS) if meta["spec"]["labels"]["supported"] else set()
    if log["meta"] != meta or set(log["output"]) != names:
        raise ValueError("mismatched observations")
    return {
        name: archive.read(path, name, key, repeat.QUERY, NAMES)
        for name, key in log["output"].items()
    }


def fit(a, cfg, samples):
    start = monotonic()
    # One cohort and parameter repetition per shard. Both policies and
    # factual draws for that design stay in the same shard.
    index, repetition = divmod(a.part, len(cfg.repeats))
    cfg.indices = [cfg.indices[index]]
    cfg.repeats = [repetition]
    for number, (path, _, study, inputs, stage, metadata) in enumerate(
        studies(a, cfg, samples), 1
    ):
        if path.is_file():
            read(path, metadata)
            continue
        label = metadata["spec"]["labels"]
        output = {}
        if label["supported"]:
            for name in READERS:
                factual = primary.observed(inputs[name], study, label["ot"])
                output[name] = archive.save(path, name, predict(factual), repeat.QUERY)
        primary.write(path, {"meta": metadata, "output": output})
        read(path, metadata)
        print(a.part, number, stage, round(monotonic() - start, 2), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--frozen")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--part", type=int, choices=range(8))
    a = p.parse_args()
    if bool(a.frozen) != (a.part is not None):
        p.error("supply part and protocol key together")
    k, cfg, samples, _, _ = frozen(a)
    if not a.frozen:
        print(k)
    else:
        fit(a, cfg, samples)
