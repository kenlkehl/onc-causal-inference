"""Cross-fitted DINA nuisances for one outer fold, exactly as Method 10 fits them.

Reuses ``fit_joint_cross_fitted_nuisance_stacks`` with the source run's resolved
TF-IDF views, stack configuration, nuisance fold count, frozen outer split, and
seed derivation (context seed = run seed + 10000 * outer fold; nuisance
random_state = seed + 10000, subfold j = seed + j + 10000), so the nuisances
match what ``neural_query_moments`` used in that run.

Parts:
* ``full``  - OOF e, m, mu0, mu1 on the outer-training rows, plus predictions
  for the outer held-out rows from the stacks fitted on all outer-training rows
  (held-out predictions are used only for the secondary held-out DINA loss).
* ``inner<j>`` - Method 10's query-inner subfold j (StratifiedKFold over the
  outer-training rows, seed = context seed): OOF nuisances on the subfold's
  training rows and predictions for its validation rows. Used for lambda/T
  tuning only; outer held-out rows are never read.

Only the text, treatment, and outcome columns are read from the dataset.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import typing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from oci.config import BoWViewConfig, TfidfNuisanceStackScientificConfig
from oci.inference.tfidf_topic_discovery import _strata, fit_joint_cross_fitted_nuisance_stacks


def build(cls, data: dict, dropped: dict, path: str = ""):
    """Construct dataclass ``cls`` from ``data``, recursing into nested dataclasses.

    Keys the current dataclass no longer has (single-valued policy labels removed
    from the schema after the source run) are dropped and recorded in ``dropped``.
    """
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if key not in fields:
            dropped[f"{path}{key}"] = value
            continue
        candidates = [hints.get(key), *typing.get_args(hints.get(key)), fields[key].default_factory]
        nested = next((c for c in candidates if isinstance(c, type) and dataclasses.is_dataclass(c)), None)
        if isinstance(value, dict) and nested is not None:
            value = build(nested, value, dropped, f"{path}{key}.")
        kwargs[key] = value
    return cls(**kwargs)


class NuisanceSettings:
    """The three nuisance settings of the run's resolved Stage 1 config.

    The full resolved config predates some current dataclass fields, so only the
    BoW views, the nuisance stack, and the nuisance fold count are parsed.
    """

    def __init__(self, applied: dict):
        mm = applied["architecture"]["multi_model_forest"]
        self.dropped_keys: dict = {}
        self.bow_views = [
            build(BoWViewConfig, view, self.dropped_keys, f"bow_views[{view['name']}].") for view in mm["bow_views"]
        ]
        self.nuisance_folds = int(mm["nuisance_folds"])
        stack = build(
            TfidfNuisanceStackScientificConfig,
            mm["tfidf_topic"]["nuisance_stack_scientific"],
            self.dropped_keys,
            "nuisance_stack_scientific.",
        )
        self.tfidf_topic = type("TfidfTopic", (), {"nuisance_stack_scientific": stack})()


def load_run(run_dir: Path):
    run_config = json.loads((run_dir / "run_config.json").read_text())
    mm = NuisanceSettings(json.loads((run_dir / "resolved_stage1_model_config.json").read_text()))
    splits = [
        json.loads(line)
        for line in (run_dir / "components/tfidf/split_provenance.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return run_config, mm, {int(s["outer_fold"]): s for s in splits}


def load_dataset(path: str, run_config: dict) -> pd.DataFrame:
    columns = [run_config["text_column"], run_config["treatment_column"], run_config["outcome_column"]]
    frame = pd.read_parquet(path, columns=columns)  # never reads oracle columns
    frame.columns = ["text", "treatment", "outcome"]
    frame["text"] = frame["text"].fillna("").astype(str)
    return frame


def query_inner_split(fit_rows, treatment, outcome, seed: int, folds: int):
    strata = _strata(treatment[fit_rows], outcome[fit_rows], outcome_binary=True)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(fit_rows)), strata))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--outer", type=int, required=True)
    parser.add_argument("--part", required=True, help="full or inner1..inner5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--query-inner-folds", type=int, default=5)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_config, mm, splits = load_run(run_dir)
    data = load_dataset(args.dataset, run_config)
    texts = data["text"].tolist()
    t = data["treatment"].to_numpy(float)
    y = data["outcome"].to_numpy(float)
    split = splits[args.outer]
    fit_rows = np.asarray(split["fit_row_ids"], dtype=int)
    heldout_rows = np.asarray(split["heldout_row_ids"], dtype=int)
    seed = int(run_config["seed"]) + 10_000 * int(args.outer)

    if args.part == "full":
        train_rows, predict_rows, random_state = fit_rows, heldout_rows, seed + 10_000
        predict_role = "outer_heldout"
    else:
        j = int(args.part.removeprefix("inner"))
        inner = query_inner_split(fit_rows, t, y, seed, args.query_inner_folds)[j - 1]
        train_rows, predict_rows = fit_rows[inner[0]], fit_rows[inner[1]]
        random_state, predict_role = seed + j + 10_000, "inner_validation"

    started = time.time()
    stacks = fit_joint_cross_fitted_nuisance_stacks(
        texts=[texts[i] for i in train_rows],
        treatment=t[train_rows],
        outcome=y[train_rows],
        outcome_binary=True,
        strata=_strata(t[train_rows], y[train_rows], outcome_binary=True),
        views=list(mm.bow_views),
        folds=int(mm.nuisance_folds),
        random_state=int(random_state),
        nuisance_stack_config=mm.tfidf_topic.nuisance_stack_scientific,
        tfidf_workers=args.workers,
        owner_cpu_budget=args.workers,
    )
    predict_texts = [texts[i] for i in predict_rows]
    frames = []
    for role, rows in (("train_oof", train_rows), (predict_role, predict_rows)):
        record = {"row_id": rows, "role": role}
        for target in ("treatment", "outcome", "mu0", "mu1"):
            if role == "train_oof":
                record[target] = np.asarray(stacks[target]["stacked_oof"], float)
            else:
                record[target] = np.asarray(stacks[target]["fitted"].predict(predict_texts)[0], float)
        frames.append(pd.DataFrame(record))
    out = pd.concat(frames, ignore_index=True)
    out["outer_fold"], out["part"], out["random_state"] = args.outer, args.part, random_state
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dropped_config_keys.json").write_text(json.dumps(mm.dropped_keys, indent=1, default=str))
    out.to_parquet(out_dir / f"outer{args.outer}_{args.part}.parquet", index=False)
    print(json.dumps({"outer": args.outer, "part": args.part, "rows": len(out),
                      "seconds": round(time.time() - started, 1)}))


if __name__ == "__main__":
    main()
