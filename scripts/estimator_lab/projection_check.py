"""Assess loss variants on identical cached predictions in development studies.

No source-specific treatment model or outcomes enter the rule for choosing
weights. Recreating a study for scoring requires its factual and scoring
data to match the cached prediction fingerprint, with no silent refitting.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network
from oci.representation_lab.calibration import Penalty

from . import banks, metrics, shrink
from .confirm_models import digest
from .transport_eval import PROJECTION

PANELS = {
    "hard": (12, 648),
    "clinical": (24, 576),
    "trajectory": (32, 288),
    "cancel": (24, 72),
    "serial": (6, 504),
    "dose": (24, 1152),
    "dense500": (32, 1152),
}


def variants(path, original):
    if digest(original) != PROJECTION:
        raise ValueError("wrong reference")
    base = network.load(original)
    out = {"reference": base}
    signatures = {"reference": PROJECTION}
    comparison = None
    for mode in ("directions", "variation"):
        p = path / (mode + ".npz")
        meta = json.loads(p.with_suffix(".json").read_text())
        stamp = meta["input_sha256"]
        spec = asdict(Penalty(mode=mode))
        if (
            (comparison is not None and comparison != stamp)
            or meta["samples"] != int(base["episodes"])
            or meta["projection_loss"] != spec
            or meta["weight_sha256"] != digest(p)
        ):
            raise ValueError("different study sample or training objective")
        comparison = stamp
        model = network.load(p)
        if json.loads(str(model["projection_loss"])) != spec:
            raise ValueError("wrong model settings")
        for key in (
            "digest",
            "format",
            "names",
            "episodes",
            "shrinkage",
            "limited_digest",
            "limited_count",
            "center",
            "sd",
            "count",
        ):
            np.testing.assert_array_equal(model[key], base[key])
        out[mode] = shrink.apply_scale(
            model,
            base["evidence_scale"],
            residual=bool(base["residual_check"]),
            overlap=bool(base["overlap_adjustment"]),
        )
        signatures[mode] = digest(p)
    return out, signatures


def evaluate(study, predictions, models):
    """Only the observed study enters this prediction boundary."""
    return {
        k: network.combine(
            study, predictions, network.channel_weights(predictions.features, m)
        )
        for k, m in models.items()
    }


def records(a, panel, models):
    _, _, version = banks.strategy(True)
    if any(str(m["digest"]) != version for m in models.values()):
        raise ValueError("different estimator")
    blocks, count = PANELS[panel]
    rows = []
    seen = set()
    skipped = []
    for i in range(blocks):
        folder = a.cache / panel / str(i)
        for ex in banks.studies(panel, i):
            code = metrics.fingerprint(ex)
            if code in seen:
                raise ValueError("duplicate study")
            seen.add(code)
            if not (folder / (code + ".npz")).is_file():
                raise ValueError(f"missing cached study in {folder}")
            pred = banks.predictions(ex, folder, 84, version)
            if not all(pred.support):
                skipped.append(code)
                continue
            estimates = evaluate(ex.study, pred, models)
            for name, mu in estimates.items():
                score = metrics.score(mu, ex)
                rows.append(
                    {
                        "panel": panel,
                        "block": i,
                        "case": code,
                        "ot": ex.study.outcome,
                        "method": name,
                        "constant": score["dvar"] < 1e-14,
                        "n": ex.study.n,
                        **score,
                    }
                )
    if len(seen) != count or len(rows) != (count - len(skipped)) * len(models):
        raise ValueError("wrong design size")
    return pd.DataFrame(rows), skipped


def tables(x, dest):
    if x.duplicated(["panel", "case", "method"]).any():
        raise ValueError("repeated results")
    groups = ["panel", "ot", "method"]
    metrics.summary(x, groups).to_csv(dest / "overall.csv", index=False)
    metrics.summary(x, [*groups, "constant"]).to_csv(
        dest / "by_variation.csv", index=False
    )
    metrics.summary(x, [*groups, "block"]).to_csv(dest / "block.csv", index=False)
    df = metrics.summary(x, ["ot", "method"])
    df.to_csv(dest / "case_weighted.csv", index=False)
    df = metrics.summary(
        x.groupby(groups, as_index=False).mean(numeric_only=True), ["ot", "method"]
    )
    df.rename(columns={"cases": "panels"}).to_csv(
        dest / "panel_weighted.csv", index=False
    )


def main(a):
    started = time.monotonic()
    models, signatures = variants(a.out, a.reference)
    base = a.out / "development"
    base.mkdir(exist_ok=True, parents=True)
    source = {
        f.name: digest(f)
        for f in (
            Path(__file__),
            Path(network.__file__),
            Path(banks.__file__),
            Path(metrics.__file__),
            Path(shrink.__file__),
            Path(shrink.__file__).with_name("fit.py"),
        )
    }
    collected = []
    for panel in a.panels:
        header = {"models": signatures, "source": source, "scope": list(PANELS[panel])}
        manifest = base / (panel + ".json")
        data = base / (panel + ".csv")
        if manifest.exists():
            info = json.loads(manifest.read_text())
            if header != info["protocol"] or digest(data) != info["digest"]:
                raise ValueError("stale predictions")
        else:
            frame, skipped = records(a, panel, models)
            frame.to_csv(data, index=False)
            info = {"protocol": header, "skipped": skipped, "digest": digest(data)}
            manifest.write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
        collected.append(pd.read_csv(data, float_precision="round_trip"))
        print(
            panel,
            len(collected[-1]),
            len(info["skipped"]),
            round(time.monotonic() - started, 2),
            flush=True,
        )
    if a.report:
        if set(a.panels) != set(PANELS):
            raise ValueError("expected complete comparison")
        a.report.mkdir(parents=True, exist_ok=True)
        tables(pd.concat(collected), a.report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, default=Path("lab/banks2"))
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--panels", nargs="+", choices=list(PANELS), default=list(PANELS))
    p.add_argument("--report", type=Path)
    main(p.parse_args())
