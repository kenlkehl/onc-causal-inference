"""AIPW ATE from out-of-fold nuisances, with OCI's ``dr_scores``."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def score_frame(patient_id: Any, fold: Any, a: np.ndarray, y: np.ndarray, nuisances: np.ndarray, clip: float) -> pd.DataFrame:
    from oci.inference.stage2_diagnostics import dr_scores

    frame = pd.DataFrame({"patient_id": np.asarray(patient_id), "fold": np.asarray(fold), "treatment": a, "outcome": y,
                          "e": nuisances[:, 0], "mu0": nuisances[:, 1], "mu1": nuisances[:, 2]})
    frame["aipw_score"] = dr_scores(y, a, frame["e"], frame["mu0"], frame["mu1"], clip=clip)
    if frame["aipw_score"].isna().any():
        raise RuntimeError("AIPW scores are missing for some patients")
    return frame


def ate(score: np.ndarray) -> dict[str, float]:
    estimate, error = float(np.mean(score)), float(np.std(score, ddof=1) / np.sqrt(len(score)))
    return {"estimate": estimate, "standard_error": error, "lower": estimate - 1.959964 * error,
            "upper": estimate + 1.959964 * error}


def unadjusted(a: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y1, y0 = y[a == 1], y[a == 0]
    estimate = float(y1.mean() - y0.mean())
    error = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    return {"estimate": estimate, "standard_error": error, "lower": estimate - 1.959964 * error,
            "upper": estimate + 1.959964 * error}
