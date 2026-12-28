"""Post hoc check: ridge logistic nuisances on the frozen states, in place of the MLP heads.

    python frozen_linear_heads.py OUT

Prints, per cell, the AIPW ATE, its difference from AIPW with the true
nuisances, and the propensity MSE. The truth is read only for scoring.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def ridge(x, y, new):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-5, -1, 5), cv=3, scoring="neg_log_loss", max_iter=300))
        return model.fit(x, y).predict_proba(new)[:, 1]


def score(a, y, e, m0, m1):
    e = np.clip(e, 0.02, 0.98)
    return (m1 - m0 + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e)).mean()


def cell(root, seed, condition):
    run = root / f"seed_{seed}" / condition
    frame = pd.read_parquet(run / "predictions" / "qwen_frozen.parquet")
    x = np.load(run / "frozen_embeddings.npy")
    a, y, fold = (frame[c].to_numpy() for c in ("treatment", "outcome", "fold"))
    e, m0, m1 = np.zeros((3, len(a)))
    for k in np.unique(fold):
        fit, new = fold != k, fold == k
        e[new] = ridge(x[fit], a[fit], x[new])
        m0[new] = ridge(x[fit & (a == 0)], y[fit & (a == 0)], x[new])
        m1[new] = ridge(x[fit & (a == 1)], y[fit & (a == 1)], x[new])
    truth = pd.read_parquet(root / "oracle" / f"seed_{seed}.parquet").set_index("patient_id").loc[frame["patient_id"]]
    p = truth["propensity"].to_numpy()
    reference = score(a, y, p, truth["p0"].to_numpy(), truth["p1"].to_numpy())
    estimate = score(a, y, e, m0, m1)
    return {"condition": condition, "seed": seed, "ate": estimate, "difference": estimate - reference, "propensity_mse": np.mean((e - p) ** 2),
            "heads_ate": score(a, y, *(frame[c].to_numpy() for c in ("e", "mu0", "mu1")))}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    table = pd.DataFrame(Parallel(n_jobs=10)(delayed(cell)(root, s, c) for c in ("T1_128", "T2_128") for s in (101, 202, 303, 404, 505)))
    print(table.round(4).to_string(index=False))
    print(table.groupby("condition").mean(numeric_only=True).drop(columns="seed").round(4))
