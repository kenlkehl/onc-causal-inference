"""Summarize the exploratory full fits, preserving revisions and failed gates."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from scripts.swarm.round7_development import ARMS, CONFIG, ROSTER, WIDE
from scripts.swarm.round7_evidence import dump
from scripts.swarm.round7_factual import require, sha
from scripts.swarm.round7_score import write_csv

NON_SURVIVAL = ("r4_01", "r5_01", "r5_02", "r5_06", "r5_07", "r5_08")
STANDARD = ("baseline", "prior")
WIDTH_FIELDS = (
    "mean_error",
    "pehe",
    "centered_pehe",
    "pred_sd",
    "flat",
    "prop_rmse",
    "hit",
    "open",
)
FIELDS = (
    "key",
    "draw",
    "extra",
    "method",
    "source",
    "input",
    "prediction",
    "seed",
    "outcome",
    "scale",
    "target",
    "true_sd",
    "withheld",
    "abstained",
    "reason",
    "ate",
    "ate_se",
    "low",
    "high",
    "hit",
    "mean_error",
    "pehe",
    "centered_pehe",
    "pred_sd",
    "flat",
    "selected_alpha",
    "prop_rmse",
    "arm_rmse",
    "ctx_prop_rmse",
    "ctx_arm_rmse",
    "neural_text_active",
    "neural_numeric_active",
    "unsupported",
    "missed",
    "false_flags",
    "seconds",
)


def jobs():
    yield from product(
        WIDE, range(2), (0, 160), (*STANDARD, "score", "mid", "score_mid")
    )
    yield from product(WIDE, range(2, 6), (0, 160), STANDARD)
    yield from product(ROSTER, range(2), (0,), ("baseline", "adjust"))
    yield from product(
        NON_SURVIVAL,
        range(2),
        (0,),
        ("prior_adjust", "prior_transfer", "prior_balanced"),
    )


def row(r):
    out = {k: r.get(k) for k in FIELDS}
    if not r["withheld"]:
        s, q, spread = r["true_sd"], r["pred_sd"], r["centered_pehe"]
        pehe = r["pehe"]
        require(
            all(math.isfinite(a) for a in (s, q, spread, pehe))
            and pehe >= spread - 1e-9,
            "Invalid error moments",
        )
        out.update(
            open=r["selected_alpha"] > 0,
            scaled_pehe=pehe / r["scale"],
            scaled_centered=spread / r["scale"],
            mean_gap_abs=math.sqrt(max(0, pehe**2 - spread**2)),
            pehe_gain_vs_flat=r["flat"] - pehe,
        )
        if min(s, q) > 1e-10:
            rho = (s * s + q * q - spread * spread) / (2 * s * q)
            require(abs(rho) <= 1 + 1e-6, "Impossible direction")
            out.update(
                correlation=float(np.clip(rho, -1, 1)), calibration_slope=rho * s / q
            )
    for k, model in (
        ("prop_weights", "e_phrase"),
        ("outcome_arm0_weights", "m_phrase"),
        ("cate_weights", "sparse_score_r"),
        ("cate_weights", "sparse_prior_r"),
    ):
        out[model] = (r.get(k) or {}).get(model)
    return out


def width_summary(rows):
    by_key = defaultdict(list)
    for r in rows:
        if r["key"] in WIDE:
            by_key[
                r["key"],
                r["method"],
                r["extra"],
                "initial" if r["draw"] < 2 else "extension",
            ].append(r)
    summary = []
    for (k, m, p, stage), group in sorted(by_key.items()):
        valid = [v for v in group if not v["abstained"]]
        item = {
            "key": k,
            "method": m,
            "extra": p,
            "stage": stage,
            "n": len(group),
            "released": len(valid),
        }
        for field in WIDTH_FIELDS:
            vals = [r[field] for r in valid]
            item[field] = float(np.mean(vals)) if vals else None
        vals = [r["correlation"] for r in valid if "correlation" in r]
        item["correlations"] = len(vals)
        item["mean_correlation"] = float(np.mean(vals)) if vals else None
        summary.append(item)
    return summary


def collect(folder, out):
    names = {"__".join(map(str, j)): j for j in jobs()}
    require(
        len(names) == 216 and {p.stem for p in folder.glob("*.json")} == names.keys(),
        "Missing or extra pilot",
    )
    seen = {}
    records = []
    sources = defaultdict(list)
    states = {}
    for name, j in sorted(names.items()):
        r = json.loads((folder / (name + ".json")).read_bytes())
        require(
            tuple(r[k] for k in ("key", "draw", "extra", "method")) == j,
            "Mislabeled pilot",
        )
        cfg = {**CONFIG, **ARMS[j[-1]]}
        require(r["config"] == cfg and r["seed"] == 0, "Unexpected settings")
        states[j[-1]] = cfg
        signature = [r[k] for k in ("input", "target", "scale", "true_sd")]
        require(
            seen.setdefault(j[:-1], signature) == signature, "Pilot pairing changed"
        )
        if r.get("file_sha256"):
            require(
                sha(folder / "values" / (name + ".npz")) == r["file_sha256"],
                "Modified saved pilot",
            )
        sources[r["source"]].append(j[-1])
        records.append(row(r))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "pilots.csv", records)
    write_csv(out / "width.csv", width_summary(records))
    dump(
        out / "pilots.json",
        {
            "configs": states,
            "source_counts": {
                source: {m: methods.count(m) for m in sorted(set(methods))}
                for source, methods in sources.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    collect(a.folder, a.out)
