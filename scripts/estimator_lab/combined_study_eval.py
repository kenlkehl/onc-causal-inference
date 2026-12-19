"""Test single and composed learners on the same previously used development panels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network as regression
from oci.learned_study import composition, levels, network

from . import banks
from . import neural_study_eval as study_eval
from .confirm_models import digest
from .fit_composition import NAMES
from .metrics import fingerprint, score, summary


def check_settings(a):
    params = json.loads(a.settings.read_text())
    if (
        params.get("version") != 1
        or params["names"] != list(NAMES)
        or params["estimator"] != digest(a.regression)
        or params["code"]["levels.py"] != digest(Path(levels.__file__))
        or params["code"]["composition.py"] != digest(Path(composition.__file__))
        or params["inputs"] != {v: digest(a.models / v / "best.pt") for v in NAMES[1:]}
    ):
        raise ValueError("wrong models or mixing weights")
    return {k: np.asarray(w) for k, w in params["weights"].items()}


def channels(bank, reg, obs, nets):
    all_preds = [levels.ensemble(bank, reg)]
    all_preds.extend(levels.neural(obs, net) for net in nets)
    return np.stack(all_preds, -1)


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    a.select, a.variants, a.refine = "best.pt", list(NAMES[1:]), True
    fitted = check_settings(a)
    fixed = regression.load(a.regression)
    nets = [network.load(a.models / name / "best.pt", device=a.device) for name in a.variants]
    if not all(n.config.refine for n in nets):
        raise ValueError("expected the expanded search")
    _, est, dig = banks.strategy(True)
    cfg = study_eval.contract(a)
    key = hashlib.sha256(
        json.dumps(
            [
                a.refine,
                cfg["budget"],
                *[cfg["version"][k + ".py"] for k in ["search", "rescreen", "evidence"]],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    cfg["mixture"] = digest(a.settings)
    cfg["code"] = digest(Path(__file__))
    cfg["indices"] = a.indices
    weights = {t: levels.one(len(NAMES), j) for j, t in enumerate(NAMES)}
    weights["swap"] = composition.swap(len(NAMES))
    rows = []
    for i in a.indices:
        for ex, folder in study_eval.trials(a, i):
            # Metadata and target are used only to check identity and score,
            # never to select fitting parameters, weighting or inputs.
            sha = fingerprint(ex)
            if not (folder / (sha + ".npz")).exists():
                raise ValueError("missing candidate estimates")
            bank = banks.predictions(ex, folder, 84, dig, est)
            cache = a.cache / key / (sha + ".pt") if a.cache else None
            evidence = study_eval.get_inputs(ex.study, cache, a.device, True)
            matrix = channels(bank, fixed, evidence, nets)
            endpoint = ex.study.outcome
            upper = ex.study.unit if endpoint != "continuous" else None
            for name, w in {**weights, "mixed": fitted[endpoint]}.items():
                pred = levels.means(matrix, w, upper=upper)
                rows.append(
                    {**ex.labels, "index": i, "method": name, "sha": sha, **score(pred, ex)}
                )
        print(a.panel, i, len(rows), flush=True)
    df = pd.DataFrame(rows)
    if df.duplicated(["method", "sha"]).any():
        raise ValueError("repeated study")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "config.json").write_text(json.dumps(cfg, sort_keys=True, indent=2) + "\n")
    df.to_csv(a.out / "cases.csv", index=False)
    keys = ["ot", "method"]
    if a.panel == "charts":
        keys += ["reader", "group"]
    for t in ("overall", "law", "index", "n", "p", "order", "view", "obs", "form"):
        if t == "overall" or t in df:
            summary(df, keys + ([] if t == "overall" else [t])).to_csv(
                a.out / (t + ".csv"), index=False
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=study_eval.DATASETS)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--group", default="develop", choices=list(study_eval.neural_panel.REFERENCE))
    p.add_argument(
        "--readers",
        nargs="+",
        choices=list(study_eval.READERS),
        default=["correlated", "reference"],
    )
    p.add_argument("--settings", type=Path, default=Path("lab/levels/fitted/settings.json"))
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument("--notes", type=Path, default=Path("lab/neural"))
    p.add_argument("--cache", type=Path, default=Path("lab/iter/cache"))
    p.add_argument("--banks", type=Path, default=Path("lab/banks2"))
    p.add_argument("--learned", type=Path, default=Path("lab/learned_banks"))
    p.add_argument("--regression", type=Path, default=Path("lab/release/regression.npz"))
    run(p.parse_args())
