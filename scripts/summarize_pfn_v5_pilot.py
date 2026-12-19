"""Validate matched histories and summarize evaluation by independent study seed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.pfn_v5_pilot import VARIANTS

MODELS = ("start",) + VARIANTS
COMPARISONS = [
    ("start", "v4"),
    ("v4", "v5"),
    ("v5", "gate"),
    ("v5", "mean"),
    ("v5", "both"),
    ("gate", "both"),
    ("mean", "both"),
]


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def summarize(rows):
    def avg(key):
        return float(np.mean([r[key] for r in rows]))

    var = avg("var")
    return {
        "studies": len(rows),
        "seeds": len({r["seed"] for r in rows}),
        "cate": np.sqrt(avg("mse")),
        "arm": np.sqrt(avg("arm")),
        "centered": np.sqrt(avg("cmse")),
        "ate_rmse": np.sqrt(np.mean([(r["pate"] - r["ate"]) ** 2 for r in rows])),
        "predicted_sd": np.sqrt(avg("pvar")),
        "true_sd": np.sqrt(var),
        "amplitude": avg("cov") / var if var > 1e-12 else None,
        "gain_vs_flat": 1 - avg("cmse") / var if var > 1e-12 else None,
    }


def compare(rows_a, rows_b, draws=5000):
    # The seed is the sampling unit even when several assignments,
    # effect laws or endpoints use the same patients.
    clusters = {}
    for a, b in zip(rows_a, rows_b, strict=True):
        clusters.setdefault(a["seed"], []).append(
            [a[k] for k in ["mse", "arm", "cmse"]]
            + [b[k] for k in ["mse", "arm", "cmse"]]
        )
    vals = np.stack([np.mean(v, 0) for v in clusters.values()])
    ix = np.random.default_rng(608421).integers(len(vals), size=(draws, len(vals)))
    out = {}
    for j, metric in enumerate(["cate", "arm", "centered"]):
        a, b = vals[:, j], vals[:, 3 + j]
        out[metric] = float(np.sqrt(b.mean()) - np.sqrt(a.mean()))
        boot = np.sqrt(b[ix].mean(1)) - np.sqrt(a[ix].mean(1))
        out[metric + "_low"], out[metric + "_high"] = np.quantile(boot, [0.025, 0.975])
    return out


def check_history(folder):
    histories = {}
    design = {}
    info = []
    for model in VARIANTS:
        design[model] = json.loads((folder / model / "design.json").read_text())
        config = design[model]
        rows = read(folder / model / "history.jsonl")
        studies = [s for r in rows for s in r["studies"]]
        assert (
            len(rows) == config["steps"]
            and len(studies) == config["steps"] * config["batch"]
        )
        assert all(np.isfinite(s["loss"]) for s in studies)
        assert all(np.isfinite(r["grad_norm"]) for r in rows)
        histories[model] = studies
        info.append(
            {
                "model": model,
                "studies": len(studies),
                "steps": len(rows),
                "mean_loss": np.mean([s["loss"] for s in studies]),
                "mean_normalized_mse": np.mean([s["rmse"] ** 2 for s in studies]),
                "reserving_two": sum(s["reserved"] == 2 for s in studies),
                "peak_gb": max(r["peak_gb"] for r in rows),
                "elapsed": rows[-1]["elapsed"],
            }
        )
    for model, h in histories.items():
        for key in ["parent_sha256", "lr", "steps", "batch", "seed"]:
            assert design[model][key] == design["v5"][key]
        if model != "v4":
            assert design[model]["library_sha256"] == design["v5"]["library_sha256"]
        for s, t in zip(h, histories["v5"], strict=True):
            for key in ["seed", "p", "n", "ot"] + (
                [] if model == "v4" else ["law", "reserved"]
            ):
                assert s[key] == t[key], (s, t)
    return info


def summarize_all(folder):
    info = check_history(folder)
    data = {m: read(folder / f"{m}.jsonl") for m in MODELS}
    cells = {}
    exact = []
    for j, row in enumerate(data["v5"]):
        for model, vals in data.items():
            assert len(vals) == len(data["v5"])
            for key in [
                "panel",
                "seed",
                "ot",
                "law",
                "obs",
                "n",
                "p",
                "var",
                "ate",
                "form",
                "link",
            ]:
                assert vals[j].get(key) == row.get(key), (model, key, j)
        panel = row["panel"]
        if panel == "exact":
            if row["obs"] == 1:
                for model, vals in data.items():
                    minus, plus, random = vals[j - 1 : j + 2]
                    assert minus["obs"] == -1 and random["obs"] == 0
                    exact.append(
                        {
                            "model": model,
                            "n": row["n"],
                            "law": row["law"],
                            "sensitivity": (plus["pate"] - minus["pate"]) / 2,
                            "solver": (plus["solver"] - minus["solver"]) / 2,
                            "positive": plus["pate"],
                            "negative": minus["pate"],
                            "randomized": random["pate"],
                            "rmse": np.sqrt((plus["mse"] + minus["mse"]) / 2),
                        }
                    )
            continue
        if panel == "control":
            labels = [row["law"] + ("_obs" if row["obs"] else "_rct")]
        else:
            labels = ["all", row["law"]]
            if panel == "clinical":
                labels.append("obs" if row["obs"] else "rct")
        for label in labels:
            cells.setdefault((panel, row["ot"], label), []).append(j)
    summary = []
    paired = []
    for (panel, ot, cell), ix in cells.items():
        meta = {"panel": panel, "ot": ot, "cell": cell}
        subset = {m: [data[m][j] for j in ix] for m in MODELS}
        for m, rows in subset.items():
            summary.append(dict(**meta, model=m, **summarize(rows)))
        for a, b in COMPARISONS:
            paired.append(
                dict(**meta, reference=a, candidate=b, **compare(subset[a], subset[b]))
            )
    for label, rows in [
        ("training", info),
        ("exact", exact),
        ("summary", summary),
        ("paired", paired),
    ]:
        with (folder / (label + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    summarize_all(cli.parse_args().folder)
